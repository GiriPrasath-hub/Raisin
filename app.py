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
# CSS (with dark mode support via CSS variables)
# ==========================================================

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

:root {
    --primary: #7B1FA2;
    --primary-light: #9C27B0;
    --primary-dark: #6A1B9A;
    --primary-dark-hover: #4A148C;
    --bg: #f3f6fb;
    --card-bg: #ffffff;
    --card-border: #ececec;
    --text: #1a1a2e;
    --text-muted: #666666;
    --text-light: #999999;
    --hover-bg: #ffffff;
    --shadow: rgba(0,0,0,.08);
    --shadow-hover: rgba(0,0,0,.12);
    --badge-bg: #F3E5F5;
    --badge-text: #6A1B9A;
    --feature-bg: #fafafa;
    --metric-bg: #ffffff;
    --success: #2E7D32;
    --result-border: #E1BEE7;
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg: #0e1117;
        --card-bg: #1b1b2f;
        --card-border: #2e2e42;
        --text: #e0e0e0;
        --text-muted: #aaaaaa;
        --text-light: #888888;
        --hover-bg: #252540;
        --shadow: rgba(0,0,0,.3);
        --shadow-hover: rgba(0,0,0,.4);
        --badge-bg: #2a1a3e;
        --badge-text: #CE93D8;
        --feature-bg: #1a1a2e;
        --metric-bg: #1b1b2f;
        --success: #66BB6A;
        --result-border: #4A148C;
    }
}

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--bg);
}

section[data-testid="stSidebar"] {
    background: var(--card-bg);
    border-right: 1px solid var(--card-border);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

.hero {
    background: linear-gradient(135deg, #6A1B9A, #8E24AA, #AB47BC);
    padding: 35px;
    border-radius: 24px;
    color: white;
    box-shadow: 0 15px 40px rgba(0,0,0,.15);
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 10px;
    color: white;
}

.hero p {
    font-size: 18px;
    opacity: .95;
    color: white;
}

.hero b {
    color: white;
}

.metric-card {
    background: var(--card-bg);
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0 8px 20px var(--shadow);
    transition: .3s;
    border: 1px solid var(--card-border);
}

.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 28px var(--shadow-hover);
}

.input-card {
    background: var(--card-bg);
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 8px 18px var(--shadow);
    border: 1px solid var(--card-border);
    margin-bottom: 20px;
}

.input-card h4 {
    color: var(--primary-dark);
    margin-bottom: 15px;
}

.section-title {
    font-size: 22px;
    font-weight: 600;
    color: var(--primary-dark);
}

.result-card {
    background: var(--card-bg);
    padding: 30px;
    border-radius: 22px;
    border: 2px solid var(--result-border);
    box-shadow: 0 10px 25px var(--shadow);
}

.result-card h2 {
    color: var(--primary-dark) !important;
}

.result-card p {
    color: var(--text-muted) !important;
}

.footer-card {
    background: var(--card-bg);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 5px 15px var(--shadow);
    margin-top: 30px;
}

.stButton>button {
    width: 100%;
    height: 58px;
    font-size: 18px;
    font-weight: 600;
    border-radius: 14px;
    background: linear-gradient(135deg, #6A1B9A, #8E24AA);
    color: white;
    border: none;
    transition: .35s;
}

.stButton>button:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(106,27,154,.30);
}

.stNumberInput {
    margin-bottom: 10px;
}

div[data-testid="stMetric"] {
    background: var(--metric-bg);
    padding: 12px;
    border-radius: 16px;
    border: 1px solid var(--card-border);
    box-shadow: 0 5px 15px var(--shadow);
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text) !important;
}

hr {
    margin-top: 2rem;
    margin-bottom: 2rem;
}

.badge {
    display: inline-block;
    padding: 8px 18px;
    background: var(--badge-bg);
    color: var(--badge-text);
    border-radius: 40px;
    font-weight: 600;
    font-size: 14px;
}

.feature {
    padding: 14px;
    background: var(--feature-bg);
    border-radius: 14px;
    margin-bottom: 12px;
    border: 1px solid var(--card-border);
}

.feature:hover {
    background: var(--hover-bg);
}

.feature h4 {
    color: var(--primary-dark);
    margin-bottom: 5px;
}

.feature p {
    color: var(--text-muted);
}

@media (prefers-color-scheme: dark) {
    .input-card h4 {
        color: #CE93D8 !important;
    }
    .section-title {
        color: #CE93D8 !important;
    }
    .result-card h2 {
        color: #CE93D8 !important;
    }
    .feature h4 {
        color: #CE93D8 !important;
    }
}

@media (max-width: 768px) {
    .hero h1 {
        font-size: 28px;
    }
    .hero p {
        font-size: 15px;
    }
    .block-container {
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Sidebar
# ==========================================================

def sidebar():
    with st.sidebar:
        st.markdown("## 🍇 Raisin AI")
        st.caption("Random Forest Classification")
        st.divider()

        st.markdown("### 📌 Features")
        st.markdown("""
- AI Prediction
- Modern Dashboard
- Clean Interface
- Random Forest Model
- Instant Results
""")

        st.divider()
        st.markdown("### 📊 Model")
        st.metric("Algorithm", "Random Forest")
        st.metric("Classes", "2")
        st.metric("Features", "7")

        st.divider()
        st.markdown("### 🧾 Target Classes")
        st.success("✅ Kecimen")
        st.info("ℹ️ Besni")

        st.divider()
        st.markdown("### 💡 Tips")
        st.info("Enter all raisin measurements accurately for the best prediction.")

        st.divider()
        st.markdown("### 📖 Prediction Guide")
        st.caption("Fill all 7 input fields in the dashboard, then click **Predict**.")

        st.divider()
        st.markdown("### ✍️ Input Instructions")
        st.caption("All values must be positive numbers. Use the suggested format.")

        st.divider()
        st.markdown("### 🏷️ Model Version")
        st.caption("v1.0.0")

        st.divider()
        st.markdown("### 👨‍💻 Developer")
        st.caption("Raisin AI Team")

        st.divider()
        st.markdown(f"<p style='color:var(--text-muted);font-size:13px;'>Session &bull; {datetime.now().strftime('%d %b %Y')}</p>", unsafe_allow_html=True)

# ==========================================================
# Hero
# ==========================================================

def hero():
    st.markdown("""
<div class="hero">
<h1>🍇 Raisin Classification System</h1>
<p>
Predict whether a raisin belongs to
<b>Kecimen</b> or
<b>Besni</b>
using a trained Random Forest machine learning model.
</p>
<br>
<span class="badge">Machine Learning</span>
&nbsp;
<span class="badge">Streamlit</span>
&nbsp;
<span class="badge">Random Forest</span>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# Dashboard Cards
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
# Feature Section
# ==========================================================

def feature_cards():
    st.markdown(
        '<div class="section-title">✨ Application Highlights</div>',
        unsafe_allow_html=True
    )
    a, b, c = st.columns(3)
    with a:
        st.markdown("""
<div class="feature">
<h4>⚡ Fast Prediction</h4>
<p>Instant inference using the trained model.</p>
</div>
""", unsafe_allow_html=True)
    with b:
        st.markdown("""
<div class="feature">
<h4>🎯 Accurate</h4>
<p>Uses supervised Random Forest classification.</p>
</div>
""", unsafe_allow_html=True)
    with c:
        st.markdown("""
<div class="feature">
<h4>📈 Clean Dashboard</h4>
<p>Modern interface with organized inputs.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# Input Dashboard
# ==========================================================

def input_dashboard():
    st.markdown(
        '<div class="section-title">📐 Input Dashboard</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
<div class="input-card">
<h4>📏 Geometry Metrics A</h4>
""", unsafe_allow_html=True)

        area = st.number_input("Area", min_value=0.0, format="%.2f", key="area")
        minor_axis_length = st.number_input("MinorAxisLength", min_value=0.0, format="%.2f", key="minor_axis_length")
        convex_area = st.number_input("ConvexArea", min_value=0.0, format="%.2f", key="convex_area")
        perimeter = st.number_input("Perimeter", min_value=0.0, format="%.2f", key="perimeter")

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
<div class="input-card">
<h4>📐 Geometry Metrics B</h4>
""", unsafe_allow_html=True)

        major_axis_length = st.number_input("MajorAxisLength", min_value=0.0, format="%.2f", key="major_axis_length")
        eccentricity = st.number_input("Eccentricity", min_value=0.0, max_value=1.5, format="%.4f", key="eccentricity")
        extent = st.number_input("Extent", min_value=0.0, max_value=1.0, format="%.4f", key="extent")

        st.markdown("</div>", unsafe_allow_html=True)

    return (
        area,
        major_axis_length,
        minor_axis_length,
        eccentricity,
        convex_area,
        extent,
        perimeter
    )

# ==========================================================
# Input Validation
# ==========================================================

def validate_inputs(
    area, major_axis_length, minor_axis_length,
    eccentricity, convex_area, extent, perimeter
):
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

def run_prediction(
    area, major_axis_length, minor_axis_length,
    eccentricity, convex_area, extent, perimeter, model
):
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button("🔍 Predict", type="primary"):
            errors = validate_inputs(
                area, major_axis_length, minor_axis_length,
                eccentricity, convex_area, extent, perimeter
            )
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
    <div style="font-size:72px;margin-bottom:5px;">🍇</div>
    <h2 style="font-weight:700;font-size:36px;margin:0;">{result}</h2>
    <p style="font-size:14px;margin-top:8px;margin-bottom:18px;">
        Prediction Status: <span style="color:var(--success);font-weight:600;">✓ Success</span>
    </p>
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
# Dataset Information
# ==========================================================

def dataset_info():
    with st.expander("📊 Dataset Information", expanded=False):
        st.markdown("""
The model is trained on the **Raisin Dataset** with morphological measurements.

| Feature | Description |
|---------|-------------|
| **Area** | Total pixel area of the raisin |
| **MajorAxisLength** | Length of the longest axis (pixels) |
| **MinorAxisLength** | Length of the shortest axis (pixels) |
| **Eccentricity** | Measure of how elongated the raisin is |
| **ConvexArea** | Area of the convex hull (pixels) |
| **Extent** | Ratio of area to bounding box area |
| **Perimeter** | Total pixel perimeter of the raisin |
""")

# ==========================================================
# About Model
# ==========================================================

def about_model():
    with st.expander("🤖 About the Model", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>🌲 Algorithm</h4>
    <p>Random Forest</p>
</div>
""", unsafe_allow_html=True)
        with c2:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>📚 Learning</h4>
    <p>Supervised Learning</p>
</div>
""", unsafe_allow_html=True)
        with c3:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>🏷️ Type</h4>
    <p>Binary Classification</p>
</div>
""", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>📐 Features</h4>
    <p>7 Numerical</p>
</div>
""", unsafe_allow_html=True)
        with c2:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>🎯 Classes</h4>
    <p>2 Classes</p>
</div>
""", unsafe_allow_html=True)
        with c3:
            st.markdown("""
<div class="feature" style="text-align:center;">
    <h4>⚡ Inference</h4>
    <p>Fast Inference</p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# Footer
# ==========================================================

def footer():
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"""
<div class="footer-card">
    <p style="font-size:15px;margin-bottom:5px;">
        Built with ❤️ using <b>Streamlit</b> · <b>Pandas</b> · <b>Scikit-Learn</b> · <b>Python</b> · <b>Random Forest</b>
    </p>
    <p style="font-size:13px;">
        © {datetime.now().year} Raisin AI. All rights reserved.
    </p>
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
    feature_cards()

    area, major_axis_length, minor_axis_length, eccentricity, convex_area, extent, perimeter = input_dashboard()

    run_prediction(
        area, major_axis_length, minor_axis_length,
        eccentricity, convex_area, extent, perimeter, model
    )

    dataset_info()
    about_model()
    footer()


if __name__ == "__main__":
    main()
