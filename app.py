import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from src.session_manager import SessionManager
from src.agent.agent import generate_and_execute

load_dotenv()

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Conversational Data Analyst",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helper: render DataFrame as styled HTML table ─────────────
def render_df(df, max_rows=50):
    """Render a pandas DataFrame as a styled HTML table that respects dark mode."""
    if df is None or df.empty:
        st.info("No data to display.")
        return
    display_df = df.head(max_rows)
    html = display_df.to_html(index=True, classes="styled-table", border=0)
    st.markdown(html, unsafe_allow_html=True)
    if len(df) > max_rows:
        st.caption(f"Showing {max_rows} of {len(df)} rows.")


# ── Custom CSS — dark theme with HIGH CONTRAST ────────────────
st.markdown("""
<style>
    /* ===== IMPORTS ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* ===== BASE ===== */
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif !important;
        background: #0b0e17 !important;
        color: #e8eaf0 !important;
    }

    /* ===== SIDEBAR ===== */
    /* Removed custom sidebar CSS to fix display issues */

    /* ===== ALL TEXT ===== */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    .stText, label, .stTextInput label, .stSelectbox label {
        color: #e0e3eb !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }
    strong, b {
        color: #ffffff !important;
    }
    code {
        color: #c4b5fd !important;
        background: rgba(139, 92, 246, 0.15) !important;
        padding: 2px 6px;
        border-radius: 4px;
    }

    /* ===== STYLED HTML TABLE (our custom render) ===== */
    .styled-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        font-family: 'Inter', sans-serif;
        margin: 8px 0;
    }
    .styled-table thead tr {
        background: #1a1d2e !important;
    }
    .styled-table thead th {
        color: #c4b5fd !important;
        font-weight: 700;
        padding: 10px 14px;
        text-align: left;
        border-bottom: 2px solid #2a2f48;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .styled-table tbody tr {
        background: #0f1220 !important;
        border-bottom: 1px solid #1a1d2e;
    }
    .styled-table tbody tr:nth-child(even) {
        background: #12151f !important;
    }
    .styled-table tbody tr:hover {
        background: rgba(139, 92, 246, 0.08) !important;
    }
    .styled-table tbody td {
        color: #d0d5e2 !important;
        padding: 8px 14px;
        max-width: 300px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    /* ===== EXPANDER ===== */
    [data-testid="stExpander"] {
        border: 1px solid #262a3d !important;
        border-radius: 12px !important;
        background: #0f1220 !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #e0e3eb !important;
        font-weight: 600 !important;
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #0f1220 !important;
    }

    /* ===== CHAT MESSAGES ===== */
    [data-testid="stChatMessage"] {
        border-radius: 12px !important;
        border: 1px solid #1e2235 !important;
        padding: 16px !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: rgba(139, 92, 246, 0.08) !important;
        border-color: rgba(139, 92, 246, 0.2) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: rgba(255, 255, 255, 0.03) !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] li {
        color: #e0e3eb !important;
    }

    /* ===== CHAT INPUT ===== */
    [data-testid="stChatInput"] {
        border-color: #2a2f48 !important;
    }
    [data-testid="stChatInput"] textarea {
        background: #12151f !important;
        color: #e8eaf0 !important;
        border: 1px solid #2a2f48 !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #6b7194 !important;
    }
    [data-testid="stChatInput"] button {
        background: #8b5cf6 !important;
        color: white !important;
        border-radius: 8px !important;
    }

    /* ===== FILE UPLOADER ===== */
    [data-testid="stFileUploader"] {
        background: #12151f !important;
        border: 2px dashed #2a2f48 !important;
        border-radius: 12px !important;
        padding: 20px !important;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] p {
        color: #9ca3b8 !important;
    }
    [data-testid="stFileUploader"] button {
        background: rgba(139, 92, 246, 0.15) !important;
        color: #c4b5fd !important;
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        background: rgba(139, 92, 246, 0.1) !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span {
        color: #c4b5fd !important;
    }

    /* ===== BUTTONS ===== */
    .stButton > button {
        border-radius: 10px !important;
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        background: rgba(139, 92, 246, 0.15) !important;
        color: #e0e3eb !important;
        font-weight: 600 !important;
        padding: 8px 20px !important;
        transition: all 0.25s ease !important;
    }
    .stButton > button:hover {
        background: rgba(139, 92, 246, 0.3) !important;
        border-color: #8b5cf6 !important;
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.25) !important;
    }

    /* ===== ALERTS / ERRORS ===== */
    [data-testid="stAlert"] {
        border-radius: 10px !important;
    }
    .stAlert [data-testid="stMarkdownContainer"] p {
        color: #f0f0f0 !important;
    }

    /* ===== SPINNER ===== */
    .stSpinner > div {
        color: #c4b5fd !important;
    }

    /* ===== SCROLLBAR ===== */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #0b0e17;
    }
    ::-webkit-scrollbar-thumb {
        background: #2a2f48;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #3d4266;
    }

    /* ===== HEADER GLOW ===== */
    .main-title {
        background: linear-gradient(135deg, #8b5cf6, #a78bfa, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 2px;
        letter-spacing: -0.02em;
    }
    .sub-title {
        color: #7c82a1 !important;
        font-size: 1.05rem;
        margin-top: 0;
        font-weight: 400;
    }

    /* ===== SIDEBAR INFO CARDS ===== */
    .info-card {
        background: linear-gradient(135deg, rgba(139,92,246,0.08), rgba(99,102,241,0.06));
        border: 1px solid rgba(139,92,246,0.15);
        border-radius: 12px;
        padding: 16px;
        margin: 10px 0;
    }
    .info-label {
        color: #7c82a1 !important;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .info-value {
        color: #e0e3eb !important;
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.2;
    }

    /* ===== HORIZONTAL RULE ===== */
    hr {
        border-color: #1e2235 !important;
        opacity: 0.6;
    }

    /* ===== CSS FIXES FOR SIDEBAR/MENU ===== */
    /* Removed some visibility: hidden rules to ensure the sidebar toggle and 
       menus are visible for debugging */

    /* ===== SUCCESS/INFO/WARNING/ERROR ===== */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1) !important;
        border: 1px solid rgba(16, 185, 129, 0.25) !important;
        color: #6ee7b7 !important;
    }
    .stInfo {
        background: rgba(59, 130, 246, 0.1) !important;
        border: 1px solid rgba(59, 130, 246, 0.25) !important;
        color: #93c5fd !important;
    }

    /* ===== CODE BLOCKS ===== */
    pre {
        background: #161929 !important;
        border: 1px solid #262a3d !important;
        border-radius: 10px !important;
    }
    pre code {
        color: #e0e3eb !important;
        background: transparent !important;
        padding: 0 !important;
    }

    /* ===== IMAGE ===== */
    [data-testid="stImage"] {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown('<p class="main-title">🧠 Conversational Data Analyst</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Upload a CSV · Get instant insights · Ask anything in plain English</p>',
    unsafe_allow_html=True,
)

# ── Sidebar: file upload & dataset info ───────────────────────
with st.sidebar:
    st.markdown("### 📂 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Drag & drop a CSV file",
        type=["csv"]
    )

    if uploaded_file:
        current_name = st.session_state.get("_uploaded_file_name")
        if current_name != uploaded_file.name:
            df = SessionManager.load_df_from_file(uploaded_file)
            SessionManager.init_session(df)
            st.session_state["_uploaded_file_name"] = uploaded_file.name
            st.rerun()

    if SessionManager.has_session():
        df = SessionManager.get_df()
        summary = SessionManager.get_data_summary(df)

        st.markdown("---")
        st.markdown("### 📊 Dataset Overview")

        st.markdown(
            f'''<div class="info-card">
                <div class="info-label">Rows × Columns</div>
                <div class="info-value">{summary["shape"][0]:,} × {summary["shape"][1]}</div>
            </div>''',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'''<div class="info-card">
                <div class="info-label">Memory</div>
                <div class="info-value">{summary["memory_mb"]} MB</div>
            </div>''',
            unsafe_allow_html=True,
        )

        col_types = f"{len(summary['numeric_cols'])} numeric · {len(summary['categorical_cols'])} categorical"
        st.markdown(
            f'''<div class="info-card">
                <div class="info-label">Column Types</div>
                <div class="info-value" style="font-size:1.05rem">{col_types}</div>
            </div>''',
            unsafe_allow_html=True,
        )

        total_nulls = sum(summary["null_counts"].values())
        total_cells = summary["shape"][0] * summary["shape"][1]
        null_pct = round(total_nulls / total_cells * 100, 1) if total_cells > 0 else 0
        st.markdown(
            f'''<div class="info-card">
                <div class="info-label">Missing Values</div>
                <div class="info-value">{total_nulls:,} <span style="font-size:0.85rem;color:#7c82a1">({null_pct}%)</span></div>
            </div>''',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### ⚡ Quick Actions")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state[SessionManager.HISTORY_KEY] = []
            st.session_state[SessionManager.MESSAGES_KEY] = []
            st.rerun()

# ── Main area: stop if no data ────────────────────────────────
if not SessionManager.has_session():
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div style="text-align:center; padding: 80px 20px;">
                <div style="font-size:4.5rem; margin-bottom:20px; filter:drop-shadow(0 0 20px rgba(139,92,246,0.3));">📊</div>
                <h3 style="color:#e0e3eb !important; font-size:1.6rem; margin-bottom:8px;">No dataset loaded</h3>
                <p style="color:#7c82a1 !important; font-size:1rem; line-height:1.6;">
                    Upload a CSV file from the sidebar to get started.<br>
                    Then ask questions like:
                </p>
                <div style="background:rgba(139,92,246,0.06); border:1px solid rgba(139,92,246,0.15);
                            border-radius:12px; padding:20px; margin-top:16px; text-align:left;">
                    <div style="color:#c4b5fd; font-size:0.95rem; margin-bottom:8px;">▸ &nbsp; "Describe the data"</div>
                    <div style="color:#c4b5fd; font-size:0.95rem; margin-bottom:8px;">▸ &nbsp; "Plot a histogram of Age"</div>
                    <div style="color:#c4b5fd; font-size:0.95rem; margin-bottom:8px;">▸ &nbsp; "Show correlation heatmap"</div>
                    <div style="color:#c4b5fd; font-size:0.95rem;">▸ &nbsp; "Train a model to predict Survived"</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

# ── We have data — show EDA + chat ────────────────────────────
df = SessionManager.get_df()
summary = SessionManager.get_data_summary(df)

# ── Dataset Header — always visible ──────────────────────────
st.markdown(
    f"""
    <div style="background:linear-gradient(135deg, rgba(139,92,246,0.1), rgba(99,102,241,0.06));
                border:1px solid rgba(139,92,246,0.2); border-radius:14px;
                padding:20px 24px; margin-bottom:16px;">
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">
            <span style="font-size:1.6rem;">📊</span>
            <span style="color:#ffffff; font-size:1.25rem; font-weight:700;">Dataset: {st.session_state.get('_uploaded_file_name', 'Unknown')}</span>
        </div>
        <div style="display:flex; gap:24px; flex-wrap:wrap;">
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Rows</span><br>
                <span style="color:#e0e3eb; font-size:1.15rem; font-weight:700;">{summary['shape'][0]:,}</span>
            </div>
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Columns</span><br>
                <span style="color:#e0e3eb; font-size:1.15rem; font-weight:700;">{summary['shape'][1]}</span>
            </div>
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Numeric</span><br>
                <span style="color:#a78bfa; font-size:1.15rem; font-weight:700;">{len(summary['numeric_cols'])}</span>
            </div>
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Categorical</span><br>
                <span style="color:#a78bfa; font-size:1.15rem; font-weight:700;">{len(summary['categorical_cols'])}</span>
            </div>
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Missing</span><br>
                <span style="color:#fca5a5; font-size:1.15rem; font-weight:700;">{sum(summary['null_counts'].values()):,}</span>
            </div>
            <div>
                <span style="color:#7c82a1; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Memory</span><br>
                <span style="color:#e0e3eb; font-size:1.15rem; font-weight:700;">{summary['memory_mb']} MB</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Data sections using HTML tables (not canvas-based st.dataframe) ──
with st.expander("📝 **Data Preview** — first 5 rows", expanded=True):
    render_df(summary["sample"], max_rows=5)

with st.expander("📊 **Statistical Summary** — describe()", expanded=False):
    render_df(summary["describe"], max_rows=50)

with st.expander("❓ **Missing Values**", expanded=False):
    null_data = []
    for col in summary["columns"]:
        n = summary["null_counts"][col]
        if n > 0:
            null_data.append({
                "Column": col,
                "Nulls": n,
                "Null %": f"{summary['null_pct'][col]}%",
            })
    if not null_data:
        st.success("✅ No missing values found in this dataset!")
    else:
        null_df = pd.DataFrame(null_data).sort_values("Nulls", ascending=False).reset_index(drop=True)
        render_df(null_df, max_rows=50)

with st.expander("🔤 **Column Details** — types, uniques, nulls", expanded=False):
    col_data = []
    for col in summary["columns"]:
        col_data.append({
            "Column": col,
            "Type": summary["dtypes"][col],
            "Unique Values": summary["unique_counts"][col],
            "Missing": summary["null_counts"][col],
        })
    render_df(pd.DataFrame(col_data), max_rows=50)

st.markdown("---")

# ── Chat interface ────────────────────────────────────────────

# Display previous messages
for msg in SessionManager.get_chat_messages():
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("figure_bytes"):
            st.image(msg["figure_bytes"])
        if msg.get("code"):
            with st.expander("💻 View generated code"):
                st.code(msg["code"], language="python")

# Chat input
if query := st.chat_input("Ask anything about your data..."):
    # Display user message
    SessionManager.add_chat_message("user", query)
    with st.chat_message("user"):
        st.markdown(query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Analyzing your data..."):
            history = SessionManager.get_conversation_history()
            response = generate_and_execute(query, df, conversation_history=history)

        # Handle errors
        if response.get("error"):
            error_msg = f"⚠️ **Error:** {response['error']}"
            st.error(error_msg)
            SessionManager.add_chat_message("assistant", error_msg)
            SessionManager.add_to_history("user", query)
            SessionManager.add_to_history("assistant", error_msg)
        else:
            parts = []

            # Explanation
            if response.get("explanation"):
                st.markdown(response["explanation"])
                parts.append(response["explanation"])

            # Result text
            if response.get("result_text"):
                st.markdown("---")
                st.markdown("**📊 Result:**")
                st.markdown(response["result_text"])
                parts.append(response["result_text"])

            # Figure
            fig_bytes = response.get("figure_bytes")
            if fig_bytes:
                st.image(fig_bytes)

            # Code
            code = response.get("generated_code")
            if code:
                with st.expander("💻 View generated code"):
                    st.code(code, language="python")

            combined = "\n\n".join(str(p) for p in parts)
            SessionManager.add_chat_message(
                "assistant",
                combined,
                figure_bytes=fig_bytes,
                code=code,
            )
            SessionManager.add_to_history("user", query)
            SessionManager.add_to_history(
                "assistant",
                combined[:500],
            )

# ── Floating "scroll to bottom" button ─────────────────────────
import streamlit.components.v1 as components
components.html(
    """
    <style>
        html, body {
            margin: 0; padding: 0;
            background: transparent !important;
            overflow: hidden;
        }
        #scroll-btn {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            border: 1px solid rgba(139,92,246,0.5);
            background: rgba(139,92,246,0.9);
            color: #fff;
            font-size: 22px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 18px rgba(139,92,246,0.4);
            transition: all 0.2s ease;
        }
        #scroll-btn:hover {
            background: #8b5cf6;
            transform: scale(1.12);
            box-shadow: 0 6px 28px rgba(139,92,246,0.55);
        }
    </style>
    <button id="scroll-btn" title="Scroll to latest message">⬇</button>
    <script>
        // Reposition the iframe container to float at bottom-right
        (function() {
            try {
                var iframe = window.frameElement;
                if (iframe) {
                    // Walk up to the Streamlit component wrapper
                    var wrapper = iframe.parentElement;
                    while (wrapper && !wrapper.hasAttribute('data-testid')) {
                        wrapper = wrapper.parentElement;
                    }
                    var target = wrapper || iframe.parentElement;
                    target.style.position = 'fixed';
                    target.style.bottom = '90px';
                    target.style.right = '30px';
                    target.style.zIndex = '999999';
                    target.style.width = '52px';
                    target.style.height = '52px';
                    target.style.background = 'transparent';
                    target.style.border = 'none';
                    target.style.boxShadow = 'none';
                    // Also style the iframe itself
                    iframe.style.border = 'none';
                    iframe.style.background = 'transparent';
                    iframe.style.width = '52px';
                    iframe.style.height = '52px';
                }
            } catch(e) { console.log('Float reposition skipped:', e); }
        })();

        // Scroll handler
        function scrollToBottom() {
            try {
                var doc = window.parent.document;
                // Scroll the main content area
                var containers = doc.querySelectorAll(
                    'section.main, [data-testid="stMain"], [data-testid="stAppViewBlockContainer"]'
                );
                containers.forEach(function(el) {
                    el.scrollTop = el.scrollHeight;
                });
                window.parent.scrollTo({ top: doc.body.scrollHeight, behavior: 'smooth' });
                
                // Focus on the chat input so it stays at the bottom
                var chatInput = doc.querySelector('[data-testid="stChatInput"] textarea');
                if (chatInput) {
                    chatInput.scrollIntoView({ behavior: 'smooth', block: 'end' });
                }
            } catch(e) { console.log('Scroll failed:', e); }
        }
        
        document.getElementById('scroll-btn').addEventListener('click', scrollToBottom);
        
        // Auto-scroll on render
        scrollToBottom();
    </script>
    """,
    height=52,
)
