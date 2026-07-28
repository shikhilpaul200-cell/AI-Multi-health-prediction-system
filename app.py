# ============================================================
# AI MULTI-DISEASE PREDICTION PLATFORM
# Modern Home Page
# ============================================================

from pathlib import Path
from textwrap import dedent

import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Multi-Disease Prediction Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIRECTORY = PROJECT_ROOT / "models"


# ============================================================
# DATA HELPERS
# ============================================================


def model_exists(filename: str) -> bool:
    """Return True when a trained model file exists."""
    return (MODELS_DIRECTORY / filename).exists()


@st.cache_data(ttl=30)
def load_dashboard_summary() -> dict:
    """Load lightweight database statistics for the home page."""
    summary = {
        "total_predictions": 0,
        "high_risk": 0,
        "latest_disease": "No records yet",
    }

    try:
        from utils.database import get_prediction_history

        history = get_prediction_history()

        if history is None or history.empty:
            return summary

        summary["total_predictions"] = int(len(history))

        if "risk_level" in history.columns:
            summary["high_risk"] = int(
                history["risk_level"]
                .astype(str)
                .str.contains("high", case=False, na=False)
                .sum()
            )

        if "disease" in history.columns:
            summary["latest_disease"] = str(history.iloc[0]["disease"])

    except Exception:
        # The home page must still work even if the database is unavailable.
        pass

    return summary


def safe_page_link(path: str, label: str, icon: str) -> None:
    """Render a full-width page link with compatibility fallback."""
    try:
        st.page_link(path, label=label, icon=icon, width="stretch")
    except TypeError:
        st.page_link(
            path,
            label=label,
            icon=icon,
            use_container_width=True,
        )
    except Exception:
        st.caption(f"Open **{label}** from the sidebar.")


def status_badge(is_ready: bool) -> str:
    """Return a styled status badge."""
    if is_ready:
        return '<span class="status-ready">● Model Ready</span>'
    return '<span class="status-pending">● Model Missing</span>'


def render_module_card(
    icon: str,
    title: str,
    description: str,
    accent_class: str,
    is_ready: bool,
    tags: list[str],
) -> None:
    """Render one disease-module card without exposing raw HTML."""
    tag_html = "".join(
        f'<span class="module-tag">{tag}</span>' for tag in tags
    )

    card_html = dedent(
        f"""
        <div class="module-card {accent_class}">
            <div class="module-header">
                <div class="module-icon">{icon}</div>
                {status_badge(is_ready)}
            </div>
            <div class="module-title">{title}</div>
            <div class="module-description">{description}</div>
            <div class="module-tags">{tag_html}</div>
        </div>
        """
    ).strip()

    st.markdown(card_html, unsafe_allow_html=True)


# ============================================================
# MODEL AND DATABASE STATUS
# ============================================================

module_status = {
    "Diabetes": model_exists("diabetes_model.pkl"),
    "Heart": model_exists("heart_model.pkl"),
    "Kidney": model_exists("kidney_model.pkl"),
    "Liver": model_exists("liver_model.pkl"),
    "Parkinson's": model_exists("parkinsons_model.pkl"),
}

ready_models = sum(module_status.values())
summary = load_dashboard_summary()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        .main .block-container {
            max-width: 1380px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 85% 8%, rgba(14, 165, 233, 0.08), transparent 28%),
                radial-gradient(circle at 10% 28%, rgba(20, 184, 166, 0.08), transparent 25%);
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            padding: 42px 46px;
            border-radius: 26px;
            background:
                linear-gradient(125deg, rgba(8, 47, 73, 0.98), rgba(15, 118, 110, 0.92));
            border: 1px solid rgba(125, 211, 252, 0.28);
            box-shadow: 0 24px 70px rgba(2, 8, 23, 0.28);
            margin-bottom: 26px;
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            width: 330px;
            height: 330px;
            right: -90px;
            top: -140px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.08);
        }

        .hero-shell::before {
            content: "";
            position: absolute;
            width: 210px;
            height: 210px;
            right: 130px;
            bottom: -150px;
            border-radius: 50%;
            background: rgba(45, 212, 191, 0.15);
        }

        .hero-content {
            position: relative;
            z-index: 2;
            max-width: 900px;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 13px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #dffcff;
            font-size: 0.84rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 18px;
        }

        .hero-title {
            color: #ffffff;
            font-size: clamp(2.1rem, 4vw, 3.5rem);
            font-weight: 850;
            letter-spacing: -0.04em;
            line-height: 1.08;
            margin-bottom: 16px;
        }

        .hero-description {
            color: rgba(240, 253, 250, 0.86);
            font-size: 1.08rem;
            line-height: 1.75;
            max-width: 780px;
        }

        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 24px;
        }

        .hero-pill {
            padding: 8px 13px;
            border-radius: 10px;
            background: rgba(2, 8, 23, 0.20);
            color: #ecfeff;
            border: 1px solid rgba(255, 255, 255, 0.12);
            font-size: 0.88rem;
            font-weight: 650;
        }

        div[data-testid="stMetric"] {
            padding: 17px 18px;
            border-radius: 17px;
            border: 1px solid rgba(148, 163, 184, 0.20);
            background: linear-gradient(
                145deg,
                rgba(15, 23, 42, 0.54),
                rgba(15, 118, 110, 0.08)
            );
            box-shadow: 0 12px 32px rgba(2, 8, 23, 0.10);
        }

        div[data-testid="stMetricLabel"] {
            opacity: 0.76;
        }

        .section-heading {
            margin-top: 10px;
            margin-bottom: 18px;
        }

        .section-kicker {
            color: #2dd4bf;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.13em;
            margin-bottom: 6px;
        }

        .section-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }

        .section-text {
            margin-top: 5px;
            opacity: 0.70;
            line-height: 1.6;
        }

        .module-card {
            min-height: 252px;
            padding: 22px;
            margin-bottom: 10px;
            border-radius: 20px;
            background: linear-gradient(
                145deg,
                rgba(15, 23, 42, 0.68),
                rgba(30, 41, 59, 0.48)
            );
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 14px 40px rgba(2, 8, 23, 0.14);
            transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
        }

        .module-card:hover {
            transform: translateY(-4px);
            border-color: rgba(45, 212, 191, 0.42);
            box-shadow: 0 20px 48px rgba(2, 8, 23, 0.22);
        }

        .accent-diabetes { border-top: 3px solid #f43f5e; }
        .accent-heart { border-top: 3px solid #fb7185; }
        .accent-kidney { border-top: 3px solid #38bdf8; }
        .accent-liver { border-top: 3px solid #a78bfa; }
        .accent-parkinsons { border-top: 3px solid #2dd4bf; }

        .module-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 16px;
        }

        .module-icon {
            display: grid;
            place-items: center;
            width: 52px;
            height: 52px;
            border-radius: 15px;
            background: rgba(255, 255, 255, 0.07);
            font-size: 1.7rem;
        }

        .module-title {
            font-size: 1.22rem;
            font-weight: 780;
            margin-bottom: 9px;
        }

        .module-description {
            min-height: 72px;
            opacity: 0.72;
            line-height: 1.55;
            font-size: 0.94rem;
        }

        .module-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 7px;
            margin-top: 17px;
        }

        .module-tag {
            padding: 5px 9px;
            border-radius: 8px;
            background: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.12);
            font-size: 0.76rem;
            opacity: 0.86;
        }

        .status-ready,
        .status-pending {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 750;
        }

        .status-ready {
            color: #86efac;
            background: rgba(34, 197, 94, 0.12);
            border: 1px solid rgba(34, 197, 94, 0.22);
        }

        .status-pending {
            color: #fcd34d;
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.22);
        }

        .workflow-card,
        .quick-card {
            min-height: 155px;
            padding: 20px;
            border-radius: 17px;
            border: 1px solid rgba(148, 163, 184, 0.17);
            background: rgba(15, 23, 42, 0.46);
        }

        .workflow-number {
            display: grid;
            place-items: center;
            width: 35px;
            height: 35px;
            border-radius: 50%;
            margin-bottom: 13px;
            background: linear-gradient(135deg, #0ea5e9, #14b8a6);
            color: #ffffff;
            font-weight: 800;
        }

        .workflow-title,
        .quick-title {
            font-size: 1.04rem;
            font-weight: 760;
            margin-bottom: 7px;
        }

        .workflow-text,
        .quick-text {
            opacity: 0.68;
            line-height: 1.55;
            font-size: 0.90rem;
        }

        .notice-box {
            padding: 18px 20px;
            border-radius: 16px;
            background: rgba(14, 165, 233, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-left: 5px solid #38bdf8;
            line-height: 1.65;
        }

        div[data-testid="stPageLink"] a,
        div[data-testid="stPageLink-NavLink"] a {
            border-radius: 12px !important;
            border: 1px solid rgba(45, 212, 191, 0.18) !important;
            background: rgba(20, 184, 166, 0.06) !important;
        }

        div[data-testid="stPageLink"] a:hover,
        div[data-testid="stPageLink-NavLink"] a:hover {
            border-color: rgba(45, 212, 191, 0.44) !important;
            background: rgba(20, 184, 166, 0.11) !important;
        }

        footer {
            visibility: hidden;
        }

        @media (max-width: 800px) {
            .hero-shell {
                padding: 30px 24px;
            }

            .module-card {
                min-height: auto;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## 🩺 AI Health Platform")
st.sidebar.caption(
    "Multi-disease risk screening powered by separately trained ML models."
)

st.sidebar.divider()
st.sidebar.markdown("### 📊 Project Progress")
st.sidebar.progress(ready_models / 5)
st.sidebar.write(f"**{ready_models} of 5 models ready**")

st.sidebar.divider()
st.sidebar.markdown("### ⚡ Quick Access")
safe_page_link(
    "pages/6_📜_Prediction_History.py",
    "Prediction History",
    "📜",
)
safe_page_link(
    "pages/7_Analytics_Dashboard.py",
    "Analytics Dashboard",
    "📊",
)

st.sidebar.divider()
st.sidebar.info(
    "Academic project only. Results are AI-generated risk estimates, "
    "not confirmed medical diagnoses."
)


# ============================================================
# HERO SECTION
# ============================================================

hero_html = dedent(
    f"""
    <section class="hero-shell">
        <div class="hero-content">
            <div class="hero-badge">✦ Academic AI Healthcare Platform</div>
            <div class="hero-title">Smarter health-risk screening with machine learning.</div>
            <div class="hero-description">
                Assess the likelihood of five major diseases using trained classification
                models, structured clinical inputs, probability-based risk levels and a
                central prediction-history dashboard.
            </div>
            <div class="hero-pills">
                <span class="hero-pill">🧠 5 Disease Models</span>
                <span class="hero-pill">📈 Probability Analysis</span>
                <span class="hero-pill">💾 SQLite History</span>
                <span class="hero-pill">📊 Analytics Dashboard</span>
            </div>
        </div>
    </section>
    """
).strip()

st.markdown(hero_html, unsafe_allow_html=True)


# ============================================================
# SUMMARY METRICS
# ============================================================

metric_1, metric_2, metric_3, metric_4 = st.columns(4)

metric_1.metric("Disease Modules", "5", help="Available prediction modules")
metric_2.metric("Models Ready", f"{ready_models}/5")
metric_3.metric("Saved Predictions", summary["total_predictions"])
metric_4.metric("High-Risk Records", summary["high_risk"])

st.write("")


# ============================================================
# DISEASE MODULES
# ============================================================

st.markdown(
    dedent(
        """
        <div class="section-heading">
            <div class="section-kicker">Prediction Suite</div>
            <div class="section-title">Choose a disease assessment</div>
            <div class="section-text">
                Each module uses disease-specific clinical measurements and a separately
                trained machine-learning model.
            </div>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

row_1_col_1, row_1_col_2, row_1_col_3 = st.columns(3)

with row_1_col_1:
    render_module_card(
        icon="🩸",
        title="Diabetes Prediction",
        description=(
            "Estimate diabetes likelihood using glucose, BMI, blood pressure, "
            "insulin, age and family-history indicators."
        ),
        accent_class="accent-diabetes",
        is_ready=module_status["Diabetes"],
        tags=["Glucose", "BMI", "Insulin"],
    )
    safe_page_link(
        "pages/1_🩸_Diabetes.py",
        "Open Diabetes Module",
        "🩸",
    )

with row_1_col_2:
    render_module_card(
        icon="❤️",
        title="Heart Disease Prediction",
        description=(
            "Analyse cardiovascular measurements such as cholesterol, blood "
            "pressure, ECG findings and exercise response."
        ),
        accent_class="accent-heart",
        is_ready=module_status["Heart"],
        tags=["Cholesterol", "ECG", "Heart Rate"],
    )
    safe_page_link(
        "pages/2_❤️_Heart.py",
        "Open Heart Module",
        "❤️",
    )

with row_1_col_3:
    render_module_card(
        icon="🩺",
        title="Kidney Disease Prediction",
        description=(
            "Assess chronic kidney-disease risk using renal markers, metabolic "
            "measurements and medical-history information."
        ),
        accent_class="accent-kidney",
        is_ready=module_status["Kidney"],
        tags=["Creatinine", "GFR", "Urine Protein"],
    )
    safe_page_link(
        "pages/3_🩺_Kidney.py",
        "Open Kidney Module",
        "🩺",
    )

row_2_col_1, row_2_col_2, row_2_col_3 = st.columns(3)

with row_2_col_1:
    render_module_card(
        icon="🫀",
        title="Liver Disease Prediction",
        description=(
            "Evaluate liver-disease likelihood using bilirubin, liver enzymes, "
            "albumin and protein measurements."
        ),
        accent_class="accent-liver",
        is_ready=module_status["Liver"],
        tags=["Bilirubin", "ALT / AST", "Albumin"],
    )
    safe_page_link(
        "pages/4_🫀_Liver.py",
        "Open Liver Module",
        "🫀",
    )

with row_2_col_2:
    render_module_card(
        icon="🧠",
        title="Parkinson's Prediction",
        description=(
            "Estimate Parkinson's likelihood using clinical, motor, cognitive "
            "and patient-history measurements."
        ),
        accent_class="accent-parkinsons",
        is_ready=module_status["Parkinson's"],
        tags=["Motor Signs", "MoCA", "UPDRS"],
    )
    safe_page_link(
        "pages/5_🧠_Parkinsons.py",
        "Open Parkinson's Module",
        "🧠",
    )

with row_2_col_3:
    st.markdown(
        dedent(
            f"""
            <div class="quick-card">
                <div class="module-icon">📊</div>
                <div class="quick-title" style="margin-top:14px;">Platform Intelligence</div>
                <div class="quick-text">
                    Review all stored predictions, filter patient records and inspect
                    disease-wise risk trends from the analytics dashboard.
                </div>
                <div class="module-tags">
                    <span class="module-tag">Latest: {summary['latest_disease']}</span>
                    <span class="module-tag">History Enabled</span>
                </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

    safe_page_link(
        "pages/7_Analytics_Dashboard.py",
        "Open Analytics Dashboard",
        "📊",
    )


# ============================================================
# WORKFLOW
# ============================================================

st.write("")
st.markdown(
    dedent(
        """
        <div class="section-heading">
            <div class="section-kicker">Simple Workflow</div>
            <div class="section-title">From patient inputs to useful insights</div>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

workflow_1, workflow_2, workflow_3 = st.columns(3)

workflow_items = [
    (
        workflow_1,
        "1",
        "Choose a module",
        "Open the disease page that matches the assessment you want to perform.",
    ),
    (
        workflow_2,
        "2",
        "Enter clinical values",
        "Provide the required measurements and confirm the educational-use notice.",
    ),
    (
        workflow_3,
        "3",
        "Review and track",
        "See probability, risk category and guidance, then review the saved record later.",
    ),
]

for column, number, title, text in workflow_items:
    with column:
        st.markdown(
            dedent(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">{number}</div>
                    <div class="workflow-title">{title}</div>
                    <div class="workflow-text">{text}</div>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )


# ============================================================
# QUICK LINKS
# ============================================================

st.write("")
st.markdown(
    dedent(
        """
        <div class="section-heading">
            <div class="section-kicker">Records & Reporting</div>
            <div class="section-title">Track every assessment in one place</div>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

quick_1, quick_2 = st.columns(2)

with quick_1:
    st.markdown(
        dedent(
            """
            <div class="quick-card">
                <div class="quick-title">📜 Prediction History</div>
                <div class="quick-text">
                    Search, filter, download and delete previously saved patient-risk records.
                </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )
    safe_page_link(
        "pages/6_📜_Prediction_History.py",
        "View Prediction History",
        "📜",
    )

with quick_2:
    st.markdown(
        dedent(
            """
            <div class="quick-card">
                <div class="quick-title">📊 Analytics Dashboard</div>
                <div class="quick-text">
                    Explore disease distribution, risk levels, probability trends and recent activity.
                </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )
    safe_page_link(
        "pages/7_Analytics_Dashboard.py",
        "View Analytics Dashboard",
        "📊",
    )


# ============================================================
# DISCLAIMER AND FOOTER
# ============================================================

st.write("")
st.markdown(
    dedent(
        """
        <div class="notice-box">
            <strong>⚠️ Medical disclaimer:</strong> This platform is an academic
            machine-learning project. Its outputs are educational risk estimates and
            must not replace professional medical advice, diagnosis, laboratory testing
            or treatment.
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

st.caption(
    "AI Multi-Disease Prediction & Health Risk Analysis Platform · "
    "Streamlit · Scikit-learn · SQLite"
)
