import streamlit as st
import pandas as pd
import numpy as np


class SessionManager:
    DF_KEY = "conversational_df"
    HISTORY_KEY = "conversation_history"
    MESSAGES_KEY = "chat_messages"

    # ── DataFrame management ──────────────────────────────────

    @staticmethod
    def init_session(df: pd.DataFrame):
        st.session_state[SessionManager.DF_KEY] = df.copy()
        # Reset conversation when a new file is uploaded
        st.session_state[SessionManager.HISTORY_KEY] = []
        st.session_state[SessionManager.MESSAGES_KEY] = []

    @staticmethod
    def has_session() -> bool:
        return SessionManager.DF_KEY in st.session_state

    @staticmethod
    def get_df() -> pd.DataFrame:
        return st.session_state.get(SessionManager.DF_KEY)

    @staticmethod
    def load_df_from_file(file_obj) -> pd.DataFrame:
        return pd.read_csv(file_obj)

    @staticmethod
    def load_df_from_path(path: str) -> pd.DataFrame:
        return pd.read_csv(path)

    # ── Conversation history (for the LLM) ────────────────────

    @staticmethod
    def get_conversation_history() -> list:
        return st.session_state.get(SessionManager.HISTORY_KEY, [])

    @staticmethod
    def add_to_history(role: str, content: str):
        if SessionManager.HISTORY_KEY not in st.session_state:
            st.session_state[SessionManager.HISTORY_KEY] = []
        st.session_state[SessionManager.HISTORY_KEY].append(
            {"role": role, "content": content}
        )
        # Keep last 20 turns to avoid token overflow
        st.session_state[SessionManager.HISTORY_KEY] = st.session_state[
            SessionManager.HISTORY_KEY
        ][-20:]

    # ── Chat messages (for UI display) ────────────────────────

    @staticmethod
    def get_chat_messages() -> list:
        return st.session_state.get(SessionManager.MESSAGES_KEY, [])

    @staticmethod
    def add_chat_message(role: str, content: str, **extra):
        if SessionManager.MESSAGES_KEY not in st.session_state:
            st.session_state[SessionManager.MESSAGES_KEY] = []
        msg = {"role": role, "content": content}
        msg.update(extra)
        st.session_state[SessionManager.MESSAGES_KEY].append(msg)

    # ── Auto EDA summary ──────────────────────────────────────

    @staticmethod
    def get_data_summary(df: pd.DataFrame) -> dict:
        """Return a rich summary of the DataFrame for display."""
        numeric_df = df.select_dtypes(include="number")
        return {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "describe": df.describe(include="all").round(2),
            "null_counts": df.isnull().sum().to_dict(),
            "null_pct": (df.isnull().mean() * 100).round(1).to_dict(),
            "unique_counts": df.nunique().to_dict(),
            "sample": df.head(5),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            "numeric_cols": list(numeric_df.columns),
            "categorical_cols": list(
                df.select_dtypes(include=["object", "category"]).columns
            ),
        }
