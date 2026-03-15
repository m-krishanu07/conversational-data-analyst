"""
Sandboxed code executor.

Runs LLM-generated code in a restricted environment with a timeout.
Uses threading instead of multiprocessing for Windows compatibility.
"""

import io
import traceback
import threading

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import scipy.stats as scipy_stats
import sklearn
import builtins

# ────────────────────────────────────────────────────────────
# Safe builtins — only harmless functions are exposed
# ────────────────────────────────────────────────────────────

SAFE_BUILTINS = {
    "abs", "all", "any", "bin", "bool", "bytes", "callable", "chr",
    "dict", "dir", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "getattr", "hasattr", "hash", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next",
    "oct", "ord", "pow", "print", "range", "repr", "reversed", "round",
    "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
}

# ────────────────────────────────────────────────────────────
# Whitelisted modules that generated code may import
# ────────────────────────────────────────────────────────────

ALLOWED_MODULES = {
    "pandas": pd,
    "numpy": np,
    "matplotlib": matplotlib,
    "matplotlib.pyplot": plt,
    "matplotlib.figure": matplotlib.figure,
    "seaborn": sns,
    "plotly": __import__("plotly"),
    "plotly.express": px,
    "plotly.graph_objects": go,
    "plotly.io": pio,
    "scipy": __import__("scipy"),
    "scipy.stats": scipy_stats,
    "sklearn": sklearn,
    "math": __import__("math"),
    "re": __import__("re"),
    "collections": __import__("collections"),
    "itertools": __import__("itertools"),
    "functools": __import__("functools"),
    "datetime": __import__("datetime"),
}

# Pre-populate sub-modules of sklearn so `from sklearn.X import Y` works
_SKLEARN_SUBMODULES = [
    "sklearn.linear_model", "sklearn.tree", "sklearn.ensemble",
    "sklearn.cluster", "sklearn.decomposition", "sklearn.preprocessing",
    "sklearn.model_selection", "sklearn.metrics", "sklearn.svm",
    "sklearn.neighbors", "sklearn.naive_bayes", "sklearn.pipeline",
    "sklearn.feature_extraction", "sklearn.feature_selection",
    "sklearn.impute", "sklearn.compose",
]
for _mod_name in _SKLEARN_SUBMODULES:
    try:
        _mod = __import__(_mod_name, fromlist=[_mod_name.split(".")[-1]])
        ALLOWED_MODULES[_mod_name] = _mod
    except ImportError:
        pass

# ────────────────────────────────────────────────────────────
# Restricted import function
# ────────────────────────────────────────────────────────────

def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Only allow importing from the whitelist."""
    if name in ALLOWED_MODULES:
        return ALLOWED_MODULES[name]
    # Allow sub-module like sklearn.metrics even if only sklearn is listed
    for allowed in ALLOWED_MODULES:
        if name.startswith(allowed + "."):
            mod = __import__(name, fromlist=fromlist or [name.split(".")[-1]])
            ALLOWED_MODULES[name] = mod  # cache it
            return mod
    raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")


# ────────────────────────────────────────────────────────────
# Sanitiser
# ────────────────────────────────────────────────────────────

FORBIDDEN_PATTERNS = [
    "import os", "import sys", "import subprocess", "import socket",
    "import requests", "import http", "import urllib",
    "subprocess.", "os.system", "os.popen",
    "open(", "__import__", "eval(", "exec(",
    "compile(", "globals(", "locals(",
]

# Import lines for modules that are ALREADY in the sandbox globals.
# The LLM sometimes generates these, causing crashes like
# "cannot import name 'pyplot' from 'matplotlib.pyplot'"
import re as _re

_STRIP_IMPORT_PATTERNS = [
    # import matplotlib / matplotlib.pyplot / etc.
    r"^\s*import\s+matplotlib(?:\.\w+)*(?:\s+as\s+\w+)?\s*$",
    r"^\s*from\s+matplotlib(?:\.\w+)*\s+import\s+.*$",
    # import seaborn
    r"^\s*import\s+seaborn(?:\s+as\s+\w+)?\s*$",
    r"^\s*from\s+seaborn\s+import\s+.*$",
    # import pandas / numpy
    r"^\s*import\s+pandas(?:\s+as\s+\w+)?\s*$",
    r"^\s*import\s+numpy(?:\s+as\s+\w+)?\s*$",
    r"^\s*from\s+pandas\s+import\s+.*$",
    r"^\s*from\s+numpy\s+import\s+.*$",
    # import plotly
    r"^\s*import\s+plotly(?:\.\w+)*(?:\s+as\s+\w+)?\s*$",
    r"^\s*from\s+plotly(?:\.\w+)*\s+import\s+.*$",
    # import scipy.stats
    r"^\s*import\s+scipy(?:\.\w+)*(?:\s+as\s+\w+)?\s*$",
    r"^\s*from\s+scipy(?:\.\w+)*\s+import\s+.*$",
]

_COMPILED_STRIP = [_re.compile(p) for p in _STRIP_IMPORT_PATTERNS]


def _clean_imports(code: str) -> str:
    """Strip import lines for modules that are already pre-loaded in the sandbox."""
    cleaned_lines = []
    for line in code.split("\n"):
        if any(pat.match(line) for pat in _COMPILED_STRIP):
            # Keep the line as a comment so indentation isn't broken
            cleaned_lines.append(f"# (pre-loaded) {line.strip()}")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _sanitize_code(code: str) -> str:
    for pattern in FORBIDDEN_PATTERNS:
        if pattern in code:
            raise ValueError(f"Forbidden operation detected: `{pattern}`")
    code = _clean_imports(code)
    return code


# ────────────────────────────────────────────────────────────
# Figure serialisation helpers
# ────────────────────────────────────────────────────────────

def _serialize_matplotlib_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _serialize_plotly_fig(fig):
    return pio.to_image(fig, format="png", width=900, height=600)


# ────────────────────────────────────────────────────────────
# Thread-based runner
# ────────────────────────────────────────────────────────────

def _run_in_thread(code: str, df: pd.DataFrame, result_holder: dict):
    """Execute the code inside a restricted namespace, store result."""
    try:
        safe_builtins = {
            k: getattr(builtins, k)
            for k in SAFE_BUILTINS
            if hasattr(builtins, k)
        }
        safe_builtins["__import__"] = _restricted_import

        safe_globals = {
            "__builtins__": safe_builtins,
            "pd": pd,
            "np": np,
            "plt": plt,
            "sns": sns,
            "px": px,
            "go": go,
            "scipy_stats": scipy_stats,
            "sklearn": sklearn,
        }

        exec(code, safe_globals)

        if "run" not in safe_globals:
            result_holder["error"] = (
                "Generated code does not define a `run(df)` function."
            )
            return

        result_text, fig = safe_globals["run"](df.copy())

        # Serialize figure
        figure_bytes = None
        figure_type = None
        if fig is not None:
            if isinstance(fig, matplotlib.figure.Figure):
                figure_bytes = _serialize_matplotlib_fig(fig)
                figure_type = "matplotlib"
            elif hasattr(fig, "to_json"):  # plotly figure
                try:
                    figure_bytes = _serialize_plotly_fig(fig)
                    figure_type = "plotly"
                except Exception:
                    # Fallback: convert plotly to HTML string
                    figure_bytes = pio.to_html(fig, full_html=False).encode()
                    figure_type = "plotly_html"

        # Convert result_text
        if isinstance(result_text, pd.DataFrame):
            result_holder["result_text"] = result_text.to_markdown(index=False)
        elif not isinstance(result_text, str):
            result_holder["result_text"] = str(result_text)
        else:
            result_holder["result_text"] = result_text

        result_holder["figure_bytes"] = figure_bytes
        result_holder["figure_type"] = figure_type

    except Exception:
        result_holder["error"] = traceback.format_exc()


# ────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────

def safe_execute_code(code: str, df: pd.DataFrame, timeout: int = 30) -> dict:
    """
    Execute generated code in a sandboxed environment with a timeout.

    Returns
    -------
    dict with keys: result_text, figure_bytes, figure_type, error
    """
    try:
        code = _sanitize_code(code)
    except ValueError as e:
        return {"error": str(e)}

    result_holder: dict = {}
    thread = threading.Thread(target=_run_in_thread, args=(code, df, result_holder))
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        return {"error": "⏱️ Code execution timed out (30 s limit)."}

    if not result_holder:
        return {"error": "No result was returned by the generated code."}

    return result_holder
