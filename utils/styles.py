from pathlib import Path

import streamlit as st


def apply_global_styles():
    """Apply the same dashboard styling to every page."""
    stylesheet = Path(__file__).resolve().parent.parent / "assets" / "styles.css"
    st.html(f"<style>{stylesheet.read_text(encoding='utf-8')}</style>")
