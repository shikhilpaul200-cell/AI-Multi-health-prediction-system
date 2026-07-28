import streamlit as st


def apply_global_styles():
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1250px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .hero-card {
            padding: 28px 30px;
            border-radius: 18px;
            border: 1px solid rgba(120, 120, 120, 0.25);
            background: linear-gradient(
                135deg,
                rgba(220, 38, 38, 0.12),
                rgba(15, 23, 42, 0.08)
            );
            margin-bottom: 22px;
        }

        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 8px;
        }

        .hero-text {
            font-size: 1rem;
            opacity: 0.85;
            line-height: 1.6;
        }

        .result-positive {
            padding: 22px;
            border-radius: 16px;
            border-left: 6px solid #dc2626;
            background: rgba(220, 38, 38, 0.10);
            margin-top: 12px;
        }

        .result-negative {
            padding: 22px;
            border-radius: 16px;
            border-left: 6px solid #16a34a;
            background: rgba(22, 163, 74, 0.10);
            margin-top: 12px;
        }

        .result-moderate {
            padding: 22px;
            border-radius: 16px;
            border-left: 6px solid #f59e0b;
            background: rgba(245, 158, 11, 0.10);
            margin-top: 12px;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(120, 120, 120, 0.20);
            padding: 14px;
            border-radius: 14px;
        }

        div[data-testid="stFormSubmitButton"] > button {
            min-height: 48px;
            border-radius: 12px;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True
    )