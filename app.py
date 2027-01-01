import os
import base64
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from alerts_weather import fetch_open_meteo_features, load_alerts, save_alert
# ---------------------------------------------------------
# AgriShield AI - Smart Pest Outbreak Warning System
# ---------------------------------------------------------
st.set_page_config(
    page_title="AgriShield AI | Pest Protection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "tuned_decision_tree_model.pkl"
# Load AgriShield AI background image
with open("agriguard_bg.png", "rb") as image_file:
    bg_base64 = base64.b64encode(image_file.read()).decode()

# Light, agriculture-inspired styling
st.markdown(
    """
    <style>
      /* Main dashboard background */
      .stApp {
        min-height: 100vh;
        background-image:
          linear-gradient(rgba(245,248,244,0.15), rgba(245,248,244,0.15)),
          url("data:image/png;base64,{bg_base64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
      }

      /* Transparent Streamlit header */
      header[data-testid="stHeader"] {
        background: transparent !important;
      }

      [data-testid="stToolbar"] {
        background: transparent !important;
      }

      /* Green sidebar */
      section[data-testid="stSidebar"] {
        background: #123c2b;
        min-height: 100vh;
        height: 100vh;
      }

      section[data-testid="stSidebar"] > div:first-child {
        min-height: 100vh;
        height: 100vh;
      }

      [data-testid="stSidebar"] * {
        color: #ffffff !important;
      }

      /* Branding subtitle */
      .agri-subtitle {
        color: #647568;
        font-size: 0.98rem;
        margin-top: -12px;
      }

      /* Metric cards remain white with dark readable text */
      div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e3ebe2;
        padding: 16px 18px;
        border-radius: 14px;
      }

      /* Content cards */
      .section-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid #e3ebe2;
        padding: 18px;
        border-radius: 14px;
        margin-bottom: 12px;
      }

      .small-note {
        color: #647568;
        font-size: 0.86rem;
      }

      /* Apply readable heading styles across ALL main pages */
      .stApp [data-testid="stMain"] h1,
      .stApp [data-testid="stMain"] h2,
      .stApp [data-testid="stMain"] h3,
      .stApp [data-testid="stMain"] h4 {
        color: #123c2b !important;
        text-shadow: 1px 1px 3px rgba(255,255,255,0.95);
        font-weight: 700;
      }

      /* Soft light background behind section headings on every page */
      .stApp [data-testid="stMain"] h2,
      .stApp [data-testid="stMain"] h3 {
        background: rgba(255,255,255,0.42);
        padding: 6px 10px;
        border-radius: 8px;
      }

      /* Readable text throughout every main page */
      .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
      .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
      .stApp [data-testid="stMain"] label,
      .stApp [data-testid="stMain"] .stCaption {
        color: #173f2e !important;
        text-shadow: 0 1px 2px rgba(255,255,255,0.95);
      }

      /* Dedicated readable panel for the About Project page */
      .about-project-card {
        background: rgba(255,255,255,0.90);
        border: 1px solid #dce8dc;
        border-radius: 14px;
        padding: 22px 26px;
        margin: 12px 0 20px 0;
        color: #173f2e !important;
        box-shadow: 0 2px 10px rgba(18,60,43,0.10);
      }

      .about-project-card h3 {
        color: #123c2b !important;
        text-shadow: none !important;
        background: transparent !important;
        padding: 0 !important;
        margin-top: 0;
      }

      .about-project-card p,
      .about-project-card li,
      .about-project-card strong {
        color: #173f2e !important;
        text-shadow: none !important;
        line-height: 1.65;
      }

      /* Force Streamlit's slider accent from red to AgriShield dark green */
      :root {
        --primary-color: #123c2b !important;
      }

      [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background: #123c2b !important;
        border: 2px solid #ffffff !important;
        box-shadow: 0 0 0 2px rgba(18,60,43,0.28) !important;
      }

      [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]:focus {
        box-shadow: 0 0 0 3px rgba(18,60,43,0.40) !important;
      }

      /* BaseWeb paints the selected slider track with Streamlit's accent */
      [data-testid="stSlider"] [data-baseweb="slider"] div[style*="background-color: rgb(255, 75, 75)"],
      [data-testid="stSlider"] [data-baseweb="slider"] div[style*="background: rgb(255, 75, 75)"],
      [data-testid="stSlider"] [data-baseweb="slider"] div[style*="#ff4b4b"] {
        background: #123c2b !important;
        background-color: #123c2b !important;
      }

      /* Outbreak Prediction: place every slider on a light card for clear contrast */
      [data-testid="stMain"] [data-testid="stSlider"] {
        background: rgba(255,255,255,0.94) !important;
        border: 1px solid rgba(18,60,43,0.18) !important;
        border-radius: 12px !important;
        padding: 10px 14px 8px !important;
        margin: 7px 0 12px 0 !important;
        box-shadow: 0 2px 8px rgba(18,60,43,0.10) !important;
      }

      [data-testid="stMain"] [data-testid="stSlider"] *,
      [data-testid="stMain"] [data-testid="stSlider"] label,
      [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] {
        color: #102f22 !important;
        text-shadow: none !important;
        font-weight: 650 !important;
      }

      /* Make displayed slider values darker and bolder */
      [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stThumbValue"],
      [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
      [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {
        color: #102f22 !important;
        font-weight: 750 !important;
        text-shadow: none !important;
      }

      /* Protection Guide: make pest names stand out on the photo background */
      [data-testid="stMain"] [data-testid="stExpander"] summary {
        background: rgba(255,255,255,0.94) !important;
        border: 1px solid #c9d9cc !important;
        border-radius: 10px !important;
      }

      [data-testid="stMain"] [data-testid="stExpander"] summary p,
      [data-testid="stMain"] [data-testid="stExpander"] summary span,
      [data-testid="stMain"] [data-testid="stExpander"] summary svg {
        color: #123c2b !important;
        fill: #123c2b !important;
        font-weight: 700 !important;
        text-shadow: none !important;
      }

      [data-testid="stMain"] [data-testid="stExpander"] details,
      [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: rgba(255,255,255,0.90) !important;
        border-radius: 0 0 10px 10px !important;
      }

      [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
      [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] li {
        color: #173f2e !important;
        text-shadow: none !important;
      }
    </style>
    """.replace("{bg_base64}", bg_base64),
    unsafe_allow_html=True,
)

# Load the existing trained model
@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file '{MODEL_PATH}' was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "show_notifications" not in st.session_state:
    st.session_state.show_notifications = False

# Sidebar navigation
with st.sidebar:
    st.markdown("# 🌾 AgriShield AI")
    st.caption("SMART PEST OUTBREAK WARNING")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Outbreak Prediction",
            "Prediction History",
            "Protection Guide",
            "About Project",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("AI-powered crop risk monitoring")

# Common header
st.title("🌾 AgriShield AI")
st.markdown(
    '<p class="agri-subtitle">Smart Pest Outbreak Warning & Crop Protection System</p>',
    unsafe_allow_html=True,
)

high_risk_alerts = [
    record for record in st.session_state.prediction_history
    if record.get("Risk Status") == "High Risk"
]

notification_label = f"🔔 Notifications ({len(high_risk_alerts)})"
if st.button(notification_label):
    st.session_state.show_notifications = not st.session_state.show_notifications

if st.session_state.show_notifications:
    st.subheader("🔔 Notifications")

    if high_risk_alerts:
        st.warning(f"You have {len(high_risk_alerts)} high-risk alert(s).")

        for alert in reversed(high_risk_alerts):
            probability = alert.get("Outbreak Probability (%)")

            st.error(
                f"🚨 HIGH RISK: {alert.get('Pest', 'Unknown pest')} "
                f"for {alert.get('Crop', 'Unknown crop')}"
            )

            if probability is not None:
                st.write(f"Estimated outbreak probability: {probability:.1f}%")
            else:
                st.write("Outbreak probability is unavailable.")

            st.caption(f"Assessment time: {alert.get('Timestamp', 'Not available')}")
            st.caption(
                "Model-based warning only. Verify pest levels in the field; "
                "this is not a confirmed outbreak."
            )
    else:
        st.success("No high-risk alerts at the moment.")

st.divider()

history = st.session_state.prediction_history
history_df = pd.DataFrame(history)

# ---------------------------------------------------------
# 1. Dashboard Overview
# ---------------------------------------------------------
if page == "Dashboard Overview":
    st.subheader("Dashboard Overview")
    st.write("A quick summary of the pest-risk assessments completed in this session.")

    total = len(history)
    high = sum(1 for item in history if item["Risk Status"] == "High Risk")
    safe = total - high
    avg_probability = (
        sum(item["Outbreak Probability (%)"] for item in history) / total
        if total else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Assessments", total)
    c2.metric("High-Risk Alerts", high)
    c3.metric("Normal / Safe", safe)
    c4.metric("Average Risk Probability", f"{avg_probability:.1f}%")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Assessment Activity")
        if total:
            daily = history_df.copy()
            daily["Date"] = pd.to_datetime(daily["Timestamp"]).dt.strftime("%d %b")
            counts = daily.groupby("Date").size().rename("Assessments")
            st.bar_chart(counts)
        else:
            st.info("No assessments yet. Open **Outbreak Prediction** to run your first assessment.")

    with right:
        st.subheader("Risk Distribution")
        if total:
            risk_counts = history_df["Risk Status"].value_counts()
            st.bar_chart(risk_counts)
        else:
            st.info("Risk distribution will appear after your first prediction.")

    st.subheader("Recent Assessments")
    if total:
        st.dataframe(
            history_df[[
                "Timestamp", "Crop", "Pest", "Outbreak Probability (%)", "Risk Status"
            ]].tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.markdown(
            '<div class="section-card"><b>Welcome to AgriShield AI!</b><br>'
            'Run a prediction to start building your assessment history.</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# 2. Outbreak Prediction
# ---------------------------------------------------------
elif page == "Outbreak Prediction":
    st.subheader("Outbreak Risk Assessment")
    st.write(
        "Enter the crop, pest and recent weather conditions. "
        "The trained model will estimate the likelihood of an outbreak above ETL."
    )

    with st.form("prediction_form"):
        crop_col, pest_col = st.columns(2)
        with crop_col:
            crop = st.selectbox(
                "Target Crop Group",
                ["Cotton", "Wheat", "Sugarcane", "Rice", "Potato"],
            )
        with pest_col:
            pest = st.selectbox(
                "Target Pest / Disease",
                ["White Fly", "Aphids", "Rust", "Thrips", "Bollworm"],
            )

        st.markdown("#### Past 7 Days Weather")
        a, b, c = st.columns(3)
        with a:
            temp_mean = st.slider("Mean Temperature (°C)", 10.0, 45.0, 28.5)
            temp_max = st.slider("Maximum Temperature (°C)", 15.0, 50.0, 35.0)
            temp_min = st.slider("Minimum Temperature (°C)", 5.0, 35.0, 22.0)
        with b:
            rh = st.slider("Relative Humidity (%)", 10.0, 100.0, 65.0)
            rainfall = st.slider("Total Rainfall (mm)", 0.0, 150.0, 12.5)
            wind = st.slider("Wind Speed (m/s)", 0.0, 10.0, 3.2)
        with c:
            st.markdown("**Past 14 Days Weather**")
            temp_mean_14 = st.slider("14-day Mean Temperature (°C)", 10.0, 45.0, 27.0)
            rh_14 = st.slider("14-day Humidity (%)", 10.0, 100.0, 60.0)
            rainfall_14 = st.slider("14-day Total Rainfall (mm)", 0.0, 250.0, 25.0)

        submitted = st.form_submit_button(
            "🔍 Predict Outbreak Risk", type="primary", use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame({
            "Prev7d_Temp_Mean_C": [temp_mean],
            "Prev7d_Temp_Max_C": [temp_max],
            "Prev7d_Temp_Min_C": [temp_min],
            "Prev7d_RH_Pct": [rh],
            "Prev7d_Rainfall_Sum_mm": [rainfall],
            "Prev7d_Wind_Speed_ms": [wind],
            "Prev14d_Temp_Mean_C": [temp_mean_14],
            "Prev14d_RH_Pct": [rh_14],
            "Prev14d_Rainfall_Sum_mm": [rainfall_14],
            "Crop_Group": [crop],
            "Pest_or_Disease": [pest],
        })

        try:
            prediction = int(model.predict(input_df)[0])
            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                classes = list(getattr(model, "classes_", [0, 1]))
                probability = float(probabilities[classes.index(1)]) if 1 in classes else float(probabilities[-1])

            # Retain the original project's alert rule.
            risk = "High Risk" if prediction == 1 or (probability is not None and probability >= 0.50) else "Normal / Safe"
            probability_pct = probability * 100 if probability is not None else None

            record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Crop": crop,
                "Pest": pest,
                "Outbreak Probability (%)": round(probability_pct, 1) if probability_pct is not None else None,
                "Risk Status": risk,
                "Mean Temperature (°C)": temp_mean,
                "Humidity (%)": rh,
                "Rainfall (mm)": rainfall,
            }
            st.session_state.prediction_history.append(record)
save_alert(crop, pest, probability if probability is not None else float(prediction), threshold=0.50)
            st.markdown("### Prediction Result")
            metric_col, status_col = st.columns([1, 1.4])
            with metric_col:
                if probability_pct is not None:
                    st.metric("Estimated Outbreak Probability", f"{probability_pct:.1f}%")
                else:
                    st.metric("Model Output", str(prediction))
            with status_col:
                if risk == "High Risk":
                    st.error("🚨 HIGH-RISK OUTBREAK ALERT")
                    st.markdown(
                        "- Inspect the affected field and verify pest levels.\n"
                        "- Increase field monitoring and inform relevant growers.\n"
                        "- Consider locally approved integrated pest-management measures."
                    )
                else:
                    st.success("🟢 NORMAL / SAFE RISK")
                    st.markdown(
                        "- Continue routine field monitoring.\n"
                        "- Record changes in crop and pest conditions.\n"
                        "- Reassess when weather or field conditions change."
                    )

            st.caption(
                "This is a model-based warning, not a confirmed field diagnosis. "
                "Verify pest levels in the field and follow local agricultural guidance."
            )
        except Exception as exc:
            st.error(f"Prediction failed. Please check model compatibility and input features. Details: {exc}")

# ---------------------------------------------------------
# 3. Prediction History
# ---------------------------------------------------------
elif page == "Prediction History":
    st.subheader("Prediction History")
    st.write("Assessments created during the current app session.")
    if history:
        hist = pd.DataFrame(history)
        f1, f2 = st.columns(2)
        with f1:
            crop_filter = st.selectbox("Filter by crop", ["All"] + sorted(hist["Crop"].unique()))
        with f2:
            risk_filter = st.selectbox("Filter by risk", ["All"] + sorted(hist["Risk Status"].unique()))
        filtered = hist.copy()
        if crop_filter != "All":
            filtered = filtered[filtered["Crop"] == crop_filter]
        if risk_filter != "All":
            filtered = filtered[filtered["Risk Status"] == risk_filter]
        st.dataframe(filtered.iloc[::-1], use_container_width=True, hide_index=True)
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download filtered history (CSV)",
            data=csv,
            file_name="agrishield_ai_prediction_history.csv",
            mime="text/csv",
        )
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("There is no prediction history yet. Run a prediction first.")

# ---------------------------------------------------------
# 4. Protection Guide
# ---------------------------------------------------------
elif page == "Protection Guide":
    st.subheader("Crop Protection Guide")
    st.warning(
        "These are general monitoring prompts, not pesticide prescriptions. "
        "Confirm the pest and consult local agricultural extension guidance before treatment."
    )
    guide = {
        "White Fly": [
            "Inspect the underside of leaves for adults and immature stages.",
            "Monitor population trends and check for honeydew or sooty mould.",
            "Use locally recommended integrated pest-management practices."
        ],
        "Aphids": [
            "Check young shoots and the underside of leaves.",
            "Look for curled leaves, honeydew and natural predators.",
            "Avoid unnecessary broad-spectrum spraying that may harm beneficial insects."
        ],
        "Rust": [
            "Inspect leaves for characteristic rust-coloured pustules.",
            "Record affected area and monitor spread through the crop.",
            "Seek local crop-specific disease-management advice."
        ],
        "Thrips": [
            "Inspect flowers, buds and young leaves for feeding damage.",
            "Use regular field scouting to track population changes.",
            "Apply only locally approved, crop-appropriate management."
        ],
        "Bollworm": [
            "Scout cotton squares, flowers and bolls for eggs and larvae.",
            "Record damaged plant parts and larval counts.",
            "Use local economic thresholds and integrated control guidance."
        ],
    }
    for pest_name, tips in guide.items():
        with st.expander(pest_name):
            for tip in tips:
                st.markdown(f"- {tip}")

# ---------------------------------------------------------
# 5. About Project
# ---------------------------------------------------------
else:
    st.subheader("About AgriShield AI")
    st.markdown(
        """
        <div class="about-project-card">
          <h3>AgriShield AI: Smart Pest Outbreak Warning System</h3>
          <p>
            AgriShield AI uses a trained machine-learning model to estimate
            whether pest or disease pressure may exceed the Economic Threshold
            Level (ETL), based on recent environmental conditions and selected
            crop and pest categories.
          </p>
          <h3>Input Groups</h3>
          <ul>
            <li>Crop group and target pest or disease</li>
            <li>Previous 7-day weather measurements</li>
            <li>Previous 14-day weather measurements</li>
          </ul>
          <p>
            <strong>Important:</strong> AgriShield AI provides decision support.
            Model predictions should be checked against field scouting and advice
            from qualified local agricultural professionals.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("AgriShield AI • Smart Pest Outbreak Warning System")
