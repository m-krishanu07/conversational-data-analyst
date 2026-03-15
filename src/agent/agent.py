import os
import re
import time
from groq import Groq
from dotenv import load_dotenv
from src.agent.prompts import SYSTEM_PROMPT, FEW_SHOT_EXAMPLES
from src.sandbox.executor import safe_execute_code

load_dotenv()

# ── Configure Groq ────────────────────────────────────────────
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.3-70b-versatile"

MAX_RETRIES = 3
RETRY_DELAY = 10  # seconds between retries


def _build_data_context(df):
    """Create a compact text summary of the DataFrame schema for the LLM."""
    lines = [
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
        f"Columns & dtypes:",
    ]
    for col in df.columns:
        nunique = df[col].nunique()
        nulls = df[col].isna().sum()
        lines.append(f"  - {col} ({df[col].dtype}) — {nunique} unique, {nulls} nulls")
    sample = df.head(3).to_string(index=False)
    lines.append(f"\nSample rows:\n{sample}")
    return "\n".join(lines)


def _build_few_shot_messages():
    """Convert few-shot examples into user/assistant message pairs."""
    msgs = []
    for ex in FEW_SHOT_EXAMPLES:
        msgs.append({"role": "user", "content": ex["question"]})
        msgs.append({"role": "assistant", "content": ex["answer"]})
    return msgs


def _extract_code_and_explanation(model_text):
    """Extract the Python code block and any trailing explanation."""
    code_match = re.search(r"```(?:python)?\s*\n(.*?)```", model_text, re.S)
    if not code_match:
        return None, model_text.strip()
    code = code_match.group(1).strip()
    explanation = model_text[code_match.end():].strip()
    pre_text = model_text[:code_match.start()].strip()
    if pre_text:
        explanation = f"{pre_text}\n\n{explanation}" if explanation else pre_text
    return code, explanation


def _call_llm_with_retry(messages):
    """Call Groq API with automatic retry on rate-limit errors."""
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0,
                max_tokens=2048,
            )
            return response.choices[0].message.content, None
        except Exception as e:
            last_error = e
            error_str = str(e)
            # Retry on rate limit errors
            if "429" in error_str or "rate" in error_str.lower():
                if attempt < MAX_RETRIES - 1:
                    wait_time = RETRY_DELAY * (attempt + 1)
                    time.sleep(wait_time)
                    continue
            # Non-retryable error → break
            break

    return None, f"API error: {last_error}"


def generate_and_execute(query, df, conversation_history=None):
    """
    Send the user query + DataFrame context to the LLM, extract the generated
    code, execute it in the sandbox, and return the results.
    """
    data_context = _build_data_context(df)

    user_message = (
        f"Dataset info:\n{data_context}\n\n"
        f"User question: {query}"
    )

    # Build message list (OpenAI-compatible format)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_build_few_shot_messages())

    # Append prior conversation for multi-turn context
    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_message})

    model_text, error = _call_llm_with_retry(messages)

    if error:
        return {
            "error": error,
            "explanation": None,
            "generated_code": None,
            "result_text": None,
            "figure_bytes": None,
            "figure_type": None,
        }

    code, explanation = _extract_code_and_explanation(model_text)

    if not code:
        return {
            "explanation": explanation or "The model did not generate executable code.",
            "generated_code": None,
            "result_text": None,
            "figure_bytes": None,
            "figure_type": None,
            "error": None,
        }

    result = safe_execute_code(code, df)

    return {
        "explanation": explanation,
        "generated_code": code,
        "result_text": result.get("result_text"),
        "figure_bytes": result.get("figure_bytes"),
        "figure_type": result.get("figure_type"),
        "error": result.get("error"),
    }
