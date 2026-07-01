import streamlit as st
import pickle
import pandas as pd
from typing import Any
from datetime import datetime

# ==========================================================
# Configuration
# ==========================================================

MODEL_PATH = "random_forest.pkl"

st.set_page_config(
    page_title="Raisin Classifier",
    page_icon="🍇",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Model Loader
# ==========================================================

@st.cache_resource(show_spinner="Loading Random Forest Model...")
def load_model(path: str) -> Any:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error(f"Model not found: {path}")
        st.stop()
    except Exception as e:
        st.error(e)
        st.stop()

# ==========================================================
# CSS
#
# IMPORTANT: We never hardcode our own light/dark palette or rely on
# @media (prefers-color-scheme) — that reflects the OS/browser setting,
# not the theme Streamlit is actually rendering, and the two can disagree
# (that mismatch was the root cause of invisible text / a "black theme
# during light mode"). Instead we read Streamlit's own live theme
# variables (--background-color, --text-color, --secondary-background-color,
# --primary-color, --font), which Streamlit injects and keeps in sync with
# whichever theme is actually active (including the user toggling it from
# the app's Settings menu). Anything we can't express with a bare theme
# variable (borders, shadows, tints) is derived from --text-color / --brand
# with color-mix(), so it always has correct contrast in either theme.
# ==========================================================

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

:root {
    --brand: #9C27B0;
    --brand-dark: #6A1B9A;
    --brand-gradient: linear-gradient(135deg, #6A1B9A, #8E24AA, #AB47BC);
    --card-border: color-mix(in srgb, var(--text-color) 14%, transparent);
    --card-shadow: 0 8px 20px color-mix(in srgb, var(--text-color) 8%, transparent);
    --card-shadow-hover: 0 12px 28px color-mix(in srgb, var(--text-color) 14%, transparent);
    --tint: color-mix(in srgb, var(--brand) 14%, transparent);
}

html, body, [class*="css"] {
    font-family: 'Poppins', var(--font, sans-serif);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

section[data-testid="stSidebar"] {
    border-right: 1px solid var(--card-border);
}

/* Hero banner: fixed brand gradient + white text, so it's always
   legible regardless of the active theme. */
.hero {
    background: var(--brand-gradient);
    padding: 32px 36px;
    border-radius: 22px;
    color: #ffffff;
    box-shadow: 0 15px 40px rgba(0,0,0,.18);
    margin-bottom: 28px;
}
.hero h1 { font-size: 38px; font-weight: 700; margin-bottom: 8px; color: #ffffff; }
.hero p { font-size: 16px; opacity: .95; color: #ffffff; margin-bottom: 0; }
.hero b { color: #ffffff; }

.input-card {
    background: var(--secondary-background-color);
    padding: 24px;
    border-radius: 18px;
    box-shadow: var(--card-shadow);
    border: 1px solid var(--card-border);
    margin-bottom: 20px;
    color: var(--text-color);
}
.input-card h4 { color: var(--brand); margin-bottom: 14px; }

.section-title {
    font-size: 21px;
    font-weight: 600;
    color: var(--brand);
    margin-bottom: 4px;
}

.result-card {
    background: var(--secondary-background-color);
    padding: 28px;
    border-radius: 20px;
    border: 2px solid var(--brand);
    box-shadow: var(--card-shadow);
    color: var(--text-color);
}
.result-card h2 { color: var(--brand) !important; margin: 4px 0; }
.result-card p { color: var(--text-color) !important; opacity: .8; }

.footer-card {
    background: var(--secondary-background-color);
    padding: 18px;
    border-radius: 16px;
    text-align: center;
    box-shadow: var(--card-shadow);
    margin-top: 24px;
    border: 1px solid var(--card-border);
    color: var(--text-color);
}

.stButton>button {
    width: 100%;
    height: 56px;
    font-size: 17px;
    font-weight: 600;
    border-radius: 14px;
    background: var(--brand-gradient);
    color: #ffffff;
    border: none;
    transition: .3s;
}
.stButton>button:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px color-mix(in srgb, var(--brand) 35%, transparent);
}

div[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    padding: 12px;
    border-radius: 14px;
    border: 1px solid var(--card-border);
}

hr { margin: 1.75rem 0; }

.badge {
    display: inline-block;
    padding: 6px 16px;
    background: rgba(255,255,255,.18);
    color: #ffffff;
    border-radius: 40px;
    font-weight: 600;
    font-size: 13px;
}

.feature {
    padding: 14px;
    background: var(--tint);
    border-radius: 14px;
    border: 1px solid var(--card-border);
    color: var(--text-color);
}
.feature h4 { color: var(--brand); margin-bottom: 4px; }
.feature p { opacity: .85; margin: 0; }

@media (max-width: 768px) {
    .hero h1 { font-size: 26px; }
    .hero p { font-size: 14px; }
    .block-container { padding-left: 1.5rem; padding-right: 1.5rem; }
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Sidebar — trimmed to what's actually useful at a glance
# ==========================================================

def sidebar():
    with st.sidebar:
        st.markdown("## 🍇 Raisin AI")
        st.caption("Random Forest Classification")
        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Classes", "2")
        with c2:
            st.metric("Features", "7")

        st.divider()
        st.markdown("**🧾 Target Classes**")
        st.success("Kecimen")
        st.info("Besni")

        st.divider()
        st.caption("💡 Fill in all 7 measurements on the right, then click **Predict**. All values must be positive numbers.")

        st.divider()
        st.caption(f"v1.0.0 · {datetime.now().strftime('%d %b %Y')}")

# ==========================================================
# Hero
# ==========================================================

def hero():
    st.markdown("""
<div class="hero">
<h1>🍇 Raisin Classification System</h1>
<p>
Predict whether a raisin belongs to <b>Kecimen</b> or <b>Besni</b>
using a trained Random Forest machine learning model.
</p>
<br>
<span class="badge">Machine Learning</span>&nbsp;
<span class="badge">Streamlit</span>&nbsp;
<span class="badge">Random Forest</span>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# Top Metrics
# ==========================================================

def top_metrics():
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Classes", "2")
    with c2:
        st.metric("Input Features", "7")
    with c3:
        st.metric("Model", "RF")
    with c4:
        st.metric("Status", "Ready")

# ==========================================================
# Input Dashboard
# ==========================================================

def input_dashboard():
    st.markdown('<div class="section-title">📐 Input Dashboard</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="input-card"><h4>📏 Geometry Metrics A</h4>', unsafe_allow_html=True)
        area = st.number_input("Area", min_value=0.0, format="%.2f", key="area")
        minor_axis_length = st.number_input("MinorAxisLength", min_value=0.0, format="%.2f", key="minor_axis_length")
        convex_area = st.number_input("ConvexArea", min_value=0.0, format="%.2f", key="convex_area")
        perimeter = st.number_input("Perimeter", min_value=0.0, format="%.2f", key="perimeter")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="input-card"><h4>📐 Geometry Metrics B</h4>', unsafe_allow_html=True)
        major_axis_length = st.number_input("MajorAxisLength", min_value=0.0, format="%.2f", key="major_axis_length")
        eccentricity = st.number_input("Eccentricity", min_value=0.0, max_value=1.5, format="%.4f", key="eccentricity")
        extent = st.number_input("Extent", min_value=0.0, max_value=1.0, format="%.4f", key="extent")
        st.markdown("</div>", unsafe_allow_html=True)

    return (
        area, major_axis_length, minor_axis_length,
        eccentricity, convex_area, extent, perimeter
    )

# ==========================================================
# Input Validation
# ==========================================================

def validate_inputs(area, major_axis_length, minor_axis_length, eccentricity, convex_area, extent, perimeter):
    errors = []
    if area <= 0:
        errors.append("Area must be greater than 0.")
    if major_axis_length <= 0:
        errors.append("MajorAxisLength must be greater than 0.")
    if minor_axis_length <= 0:
        errors.append("MinorAxisLength must be greater than 0.")
    if eccentricity <= 0:
        errors.append("Eccentricity must be greater than 0.")
    if convex_area <= 0:
        errors.append("ConvexArea must be greater than 0.")
    if extent <= 0:
        errors.append("Extent must be greater than 0.")
    if perimeter <= 0:
        errors.append("Perimeter must be greater than 0.")
    if minor_axis_length > major_axis_length:
        errors.append("MinorAxisLength should not exceed MajorAxisLength.")
    return errors

# ==========================================================
# Prediction Section
# ==========================================================

def run_prediction(area, major_axis_length, minor_axis_length, eccentricity, convex_area, extent, perimeter, model):
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button("🔍 Predict", type="primary"):
            errors = validate_inputs(area, major_axis_length, minor_axis_length, eccentricity, convex_area, extent, perimeter)
            if errors:
                for err in errors:
                    st.warning(err)
                st.session_state.pop("prediction_result", None)
                return

            input_data = pd.DataFrame({
                "Area": [area],
                "MajorAxisLength": [major_axis_length],
                "MinorAxisLength": [minor_axis_length],
                "Eccentricity": [eccentricity],
                "ConvexArea": [convex_area],
                "Extent": [extent],
                "Perimeter": [perimeter]
            })

            with st.spinner("Analyzing raisins..."):
                try:
                    start_time = datetime.now()
                    prediction = model.predict(input_data)[0]
                    end_time = datetime.now()
                    prediction_time = (end_time - start_time).total_seconds()

                    result = "Kecimen" if prediction == 1 else "Besni"

                    confidence = None
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(input_data)[0]
                        confidence = max(proba) * 100

                    st.session_state["prediction_result"] = result
                    st.session_state["prediction_time"] = prediction_time
                    st.session_state["confidence"] = confidence

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    return

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        prediction_time = st.session_state["prediction_time"]
        confidence = st.session_state.get("confidence")

        st.markdown(f"""
<div class="result-card" style="text-align:center;">
    <div style="font-size:64px;margin-bottom:4px;">🍇</div>
    <h2 style="font-weight:700;font-size:34px;">{result}</h2>
    <p style="font-size:14px;margin-bottom:0;">✓ Prediction complete</p>
</div>
""", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Prediction Time", f"{prediction_time:.4f}s")
        with m2:
            st.metric("Model", "Random Forest")
        with m3:
            label = f"{confidence:.2f}%" if confidence is not None else "N/A"
            st.metric("Confidence", label)

# ==========================================================
# Info section — dataset + model details, tucked into one
# collapsed expander so the dashboard stays focused.
# ==========================================================

def info_section():
    with st.expander("ℹ️ Dataset & Model Details", expanded=False):
        tab1, tab2 = st.tabs(["📊 Dataset", "🤖 Model"])

        with tab1:
            st.markdown("""
Trained on the **Raisin Dataset** using morphological measurements extracted from raisin images.

| Feature | Description |
|---|---|
| **Area** | Total pixel area of the raisin |
| **MajorAxisLength** | Length of the longest axis (pixels) |
| **MinorAxisLength** | Length of the shortest axis (pixels) |
| **Eccentricity** | How elongated the raisin is |
| **ConvexArea** | Area of the convex hull (pixels) |
| **Extent** | Ratio of area to bounding box area |
| **Perimeter** | Total pixel perimeter of the raisin |
""")

        with tab2:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="feature" style="text-align:center;"><h4>🌲 Algorithm</h4><p>Random Forest</p></div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="feature" style="text-align:center;"><h4>📚 Learning</h4><p>Supervised</p></div>', unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="feature" style="text-align:center;"><h4>🏷️ Type</h4><p>Binary Classification</p></div>', unsafe_allow_html=True)

# ==========================================================
# Footer
# ==========================================================

def footer():
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"""
<div class="footer-card">
    <p style="font-size:14px;margin-bottom:4px;">Built with ❤️ using Streamlit · Pandas · Scikit-Learn</p>
    <p style="font-size:12px;opacity:.7;margin:0;">© {datetime.now().year} Raisin AI</p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# Main
# ==========================================================

def main():
    model = load_model(MODEL_PATH)

    inject_css()
    sidebar()
    hero()
    top_metrics()

    area, major_axis_length, minor_axis_length, eccentricity, convex_area, extent, perimeter = input_dashboard()

    run_prediction(
        area, major_axis_length, minor_axis_length,
        eccentricity, convex_area, extent, perimeter, model
    )

    info_section()
    footer()


if __name__ == "__main__":
    main()