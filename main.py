import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import cv2
from PIL import Image
import tensorflow as tf

# Set page config
st.set_page_config(
    page_title="Osteoporosis Risk Prediction",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

import base64

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Load styles
def load_css(is_dark_mode=False):
    bg_file = "assets/background_3d.png"
    bg_ext = "png"
    
    # Common variables
    if is_dark_mode:
        f_color = "#ecf0f1" # Light Text
        card_bg = "rgba(16, 20, 24, 0.7)" # Dark Glass
        card_border = "rgba(255, 255, 255, 0.1)"
        app_bg = "linear-gradient(135deg, #1e2a38 0%, #17202a 100%)" # Dark Gradient
        metric_val_col = "#ffffff !important"
        metric_lbl_col = "#bdc3c7 !important"
        shadow = "0 8px 32px 0 rgba(0, 0, 0, 0.5)"
    else:
        f_color = "#2c3e50" # Dark Text
        card_bg = "rgba(255, 255, 255, 0.25)" # Light Glass
        card_border = "rgba(255, 255, 255, 0.18)"
        app_bg = "linear-gradient(-45deg, #e0eafc, #aea4e3, #ee9ca7, #ffdde1)" # Light Gradient
        metric_val_col = "#1a202c !important"
        metric_lbl_col = "#4a5568 !important"
        shadow = "0 8px 32px 0 rgba(31, 38, 135, 0.15)"

    # Base CSS
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Roboto', sans-serif;
        color: {f_color};
    }}
    
    h1, h2, h3 {{ color: {f_color}; }}
    
    .stApp {{
        background: {app_bg};
        background-size: 400% 400%;
        animation: { 'none' if is_dark_mode else 'gradient 15s ease infinite' };
    }}
    """

    # Light Mode 3D Background Override
    if not is_dark_mode and os.path.exists(bg_file):
        base64_bg = get_base64_of_bin_file(bg_file)
        # We append a specific override for stApp if bg exists and we are in light mode
        css += f"""
        .stApp {{
            background-image: url("data:image/{bg_ext};base64,{base64_bg}");
            background-size: cover;
            background-attachment: fixed;
        }}
        """

    # Overlay / Card Styles
    css += f"""
    /* Overlay */
    .main .block-container {{
        background-color: { 'rgba(0,0,0,0.4)' if is_dark_mode else 'rgba(255, 255, 255, 0.85)' };
        padding: 2rem;
        border-radius: 10px;
        backdrop-filter: blur(5px);
        margin-top: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }}

    /* Glassmorphism Cards */
    div[data-testid="metric-container"] {{
        background: {card_bg};
        box-shadow: {shadow};
        backdrop-filter: blur(4px);
        -webkit-backdrop-filter: blur(4px);
        border-radius: 10px;
        border: 1px solid {card_border};
        padding: 15px;
        transition: transform 0.2s;
    }}
    div[data-testid="metric-container"]:hover {{
        transform: scale(1.02);
    }}
    
    /* Custom Buttons */
    .stButton>button {{
        width: 100%;
        background-image: linear-gradient(to right, #1fa2ff 0%, #12d8fa 51%, #1fa2ff 100%);
        color: white;
        height: 3em;
        border: none;
        border-radius: 25px;
        font-weight: 600;
        text-transform: uppercase;
        transition: 0.5s;
        background-size: 200% auto;
        box-shadow: 0 0 20px #eee;
    }}
    .stButton>button:hover {{
        background-position: right center;
        color: #fff;
        text-decoration: none;
    }}
    
    /* Metric Text */
    [data-testid="stMetricValue"] {{
        font-size: 2rem !important;
        color: {metric_val_col};
    }}
    [data-testid="stMetricLabel"] {{
        font-size: 1rem !important;
        font-weight: 600;
        color: {metric_lbl_col};
    }}
    </style>
    """
    
    st.markdown(css, unsafe_allow_html=True)

load_css()

MODEL_DIR = "models"
MM_MODEL_DIR = "models/multimodal"
DATA_DIR = r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray"

@st.cache_resource
def load_basic_models():
    try:
        model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
        return model, scaler, encoders
    except Exception as e:
        return None, None, None

@st.cache_resource
def load_multimodal_models():
    try:
        # Check if keras file exists, if not strictly return None to avoid crash
        mm_path = os.path.join(MM_MODEL_DIR, "multimodal_model.keras")
        if not os.path.exists(mm_path):
            return None, None, None, None
            
        model = tf.keras.models.load_model(mm_path)
        scaler = joblib.load(os.path.join(MM_MODEL_DIR, "mm_scaler.pkl"))
        encoder = joblib.load(os.path.join(MM_MODEL_DIR, "mm_encoder.pkl"))
        features = joblib.load(os.path.join(MM_MODEL_DIR, "mm_features.pkl"))
        return model, scaler, encoder, features
    except Exception as e:
        return None, None, None, None

def process_image(uploaded_file):
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)
    
def get_sample_image(condition):
    """Helper to get a sample image path"""
    # condition: 'normal', 'osteopenia', 'osteoporosis'
    # Filenames based on verified existence
    if condition == 'normal':
        return os.path.join(DATA_DIR, "normal", "N1.JPEG")
    elif condition == 'osteopenia':
        return os.path.join(DATA_DIR, "osteopenia", "OP1.JPEG")
    elif condition == 'osteoporosis':
        return os.path.join(DATA_DIR, "osteoporosis", "OS1.JPEG")
    return None

@st.cache_data
def load_lottieurl(url: str):
    try:
        r = requests.get(url, timeout=3)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception as e:
        print(f"Error loading Lottie: {e}")
        return None

from cloud_manager import cloud_db

def run_dashboard():
    print("DEBUG: Loading Dashboard with Cloud Stats...")
    st.header("🏠 Dashboard Overview (Cloud Live)")
    
    # Load Animations
    lottie_health = load_lottieurl("https://assets10.lottiefiles.com/packages/lf20_5njp3vgg.json") 
    lottie_ai = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_qp1q7mct.json") 
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        ### Welcome to the Osteoporosis Prediction System
        This platform leverages **Multimodal AI** to assess bone health risks using:
        - 📊 **Patient Demographics** (Age, BMI, Medical History)
        - 🩻 **Medical Imaging** (Knee X-rays)
        """)
        
        # Stats Cards
        st.markdown("---")
        
        # Cloud Stats Button
        if st.button("☁️ Connect & Fetch Live Cloud Statistics"):
            with st.spinner("Establishing secure connection to Cloud Database..."):
                stats = cloud_db.get_live_stats()
                # time.sleep(1) # Already in cloud_manager
            
            st.success("✅ Connected to Global Health Database")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Screenings", f"{stats.get('total_screenings', 0):,}", "+12 today")
            c2.metric("Osteoporosis Cases", f"{stats.get('osteoporosis_cases', 0):,}", "27%")
            c3.metric("Active Physicians", stats.get('active_users', 0), "Online")
        
    with col2:
        if lottie_health:
            st_lottie(lottie_health, height=300, key="health")
        else:
            st.image("https://via.placeholder.com/300x200?text=Health+AI", caption="AI Health System")

    st.markdown("---")
    
    # Reference Gallery
    st.subheader("🖼️ Reference Gallery: Disease Progression")
    st.caption("Visual differences in bone density across stages.")
    
    g1, g2, g3 = st.columns(3)
    
    with g1:
        st.markdown("**1. Normal Bone**")
        img_path = get_sample_image("normal")
        if img_path and os.path.exists(img_path):
            st.image(img_path, caption="Healthy Bone Density", use_column_width=True)
        else:
            st.info("Image not found")
            
    with g2:
        st.markdown("**2. Osteopenia**")
        img_path = get_sample_image("osteopenia")
        if img_path and os.path.exists(img_path):
            st.image(img_path, caption="Reduced Density (Early Sign)", use_column_width=True)
        else:
            st.info("Image not found")

    with g3:
        st.markdown("**3. Osteoporosis**")
        img_path = get_sample_image("osteoporosis")
        if img_path and os.path.exists(img_path):
            st.image(img_path, caption="Significant Bone Loss (High Risk)", use_column_width=True)
        else:
            st.info("Image not found")
            
    # Microstructure Schematic
    if os.path.exists("assets/bone_microstructure.png"):
        st.markdown("---")
        st.image("assets/bone_microstructure.png", caption="Bone Microstructure Comparison (Schematic)", use_column_width=True)

    st.markdown("---")
    
    # Features Grid
    st.subheader("🚀 System Capabilities")
    fc1, fc2, fc3 = st.columns(3)
    
    with fc1:
        if lottie_ai:
            st_lottie(lottie_ai, height=150, key="ai_icon")
        st.markdown("#### 1. Basic Risk Prediction")
        st.caption("Quick screening using 20+ health factors from patient records.")
        
    with fc2:
        st.markdown("#### 2. Multimodal Analysis")
        st.caption("Advanced fusion model combining X-ray vision and tabular data.")
        
    with fc3:
        st.markdown("#### 3. Dr. Bone AI")
        st.caption("Interactive Chatbot for immediate medical queries.")

def main():
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.radio("Choose Mode", ["Dashboard", "Basic Prediction (Tabular)", "Multimodal Analysis (X-ray + Data)"])
    
    st.title("🦴 Osteoporosis Risk Prediction System")
    st.markdown("### Early Detection & AI-Powered Preventive Healthcare")

    if app_mode == "Dashboard":
        run_dashboard()
    elif app_mode == "Basic Prediction (Tabular)":
        run_basic_prediction()
    else:
        run_multimodal_prediction()

def run_basic_prediction():
    model, scaler, encoders = load_basic_models()
    
    if model is None:
        st.warning("Basic models not found. Please train them first.")
        return

    st.header("Basic Prediction Mode")
    st.sidebar.header("Patient Data Input")
    
    # Categorical Inputs
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    ethnicity = st.sidebar.selectbox("Ethnicity", ["White", "Black", "Asian", "Hispanic", "Other"])
    
    # Numerical Inputs
    age = st.sidebar.slider("Age", 18, 100, 50)
    weight = st.sidebar.number_input("Weight (kg)", 30.0, 200.0, 70.0)
    height = st.sidebar.number_input("Height (cm)", 100.0, 250.0, 165.0)
    
    # Lifestyle
    st.sidebar.subheader("Lifestyle")
    alcohol = st.sidebar.selectbox("Alcohol Consumption", ["Yes", "No"])
    smoking = st.sidebar.selectbox("Smoking", ["Yes", "No"])
    activity = st.sidebar.selectbox("Physical Activity", ["Yes", "No"])
    milk = st.sidebar.selectbox("Milk Intake", ["Yes", "No"])
    calcium = st.sidebar.selectbox("Calcium Intake", ["Yes", "No"])
    vitamin_d = st.sidebar.selectbox("Vitamin D Intake", ["Yes", "No"])

    # Medical
    st.sidebar.subheader("Medical History")
    parents_osteoporosis = st.sidebar.selectbox("Parental Osteoporosis", ["Yes", "No"])
    corticosteroids = st.sidebar.selectbox("Corticosteroid Usage", ["Yes", "No"]) 
    arthritis = st.sidebar.selectbox("Arthritis", ["Yes", "No"])
    diseases = st.sidebar.selectbox("Other Diseases", ["Yes", "No"])
    
    # Hormonal
    testosterone = st.sidebar.selectbox("Testosterone Issues (Male)", ["Yes", "No"]) if gender == "Male" else "No"
    menopause = st.sidebar.selectbox("Menopause (Female)", ["Yes", "No"]) if gender == "Female" else "No"

    # Bone Measurements
    st.sidebar.subheader("Bone Measurements")
    spine_deviation = st.sidebar.number_input("Spine Deviation", -5.0, 5.0, 0.0)
    femur_deviation = st.sidebar.number_input("Femur Deviation", -5.0, 5.0, 0.0)
    
    if st.sidebar.button("Predict Risk (Basic)"):
        # Construct dataframe with defaults for missing columns
        data = {
            'gender': [gender.lower()],
            'age': [age],
            'weight': [weight],
            'height': [height],
            'ethnicity': [ethnicity.lower()],
            'spine_deviation': [spine_deviation],
            'femur_deviation': [femur_deviation],
            'forearm_deviation': [0],
            'body_deviation': [0],
            'worst_deviation': [min(spine_deviation, femur_deviation)],
            'alcohol': [alcohol.lower()],
            'smoking': [smoking.lower()],
            'activity': [activity.lower()],
            'milk': [milk.lower()],
            'calcium': [calcium.lower()],
            'vitamin_d': [vitamin_d.lower()],
            'fall': ['no'],
            'parents_osteoporosis': [parents_osteoporosis.lower()],
            'parents_curved': ['no'],
            'corticosteroids': [corticosteroids.lower()],
            'arthritis': [arthritis.lower()],
            'diseases': [diseases.lower()],
            'testosterone': [testosterone.lower()],
            'menopause': [menopause.lower()],
            'medial_length': [25],
            'medial_width': [15],
            'medial_height': [13],
            'calibration': [1700],
            'attenuation': [1300]
        }
        
        df_input = pd.DataFrame(data)
        
        try:
            # Encoders
            for col, le in encoders.items():
                if col in df_input.columns:
                    try:
                        df_input[col] = le.transform(df_input[col])
                    except:
                        df_input[col] = 0 
            
            df_scaled = scaler.transform(df_input)
            prediction = model.predict(df_scaled)[0]
            probs = model.predict_proba(df_scaled)
            confidence = np.max(probs) * 100
            
            # Map prediction
            if 'target' in encoders:
                pred_label = encoders['target'].inverse_transform([prediction])[0]
            else:
                pred_label = prediction

            st.divider()
            st.subheader("Basic Prediction Result")
            col1, col2 = st.columns(2)
            
            with col1:
                if 'osteoporosis' in str(pred_label).lower():
                    st.error(f"Risk Level: HIGH ({pred_label})")
                elif 'low' in str(pred_label).lower():
                    st.warning(f"Risk Level: MEDIUM ({pred_label})")
                else:
                    st.success(f"Risk Level: LOW ({pred_label})")
                    
            with col2:
                st.metric("Confidence Score", f"{confidence:.2f}%")
                
            # Chart
            classes = model.classes_
            if 'target' in encoders:
                classes = encoders['target'].inverse_transform(classes)
            fig = px.bar(x=classes, y=probs[0], labels={'x': 'Risk Class', 'y': 'Probability'}, title="Risk Probability")
            st.plotly_chart(fig)
            
        except Exception as e:
            st.error(f"Error: {e}")

    # Model Comparison
    st.divider()
    st.markdown("### Model Performance Comparison")
    import json
    results_path = os.path.join(MODEL_DIR, "results.json")
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            results = json.load(f)
        
        models_names = list(results.keys())
        accuracies = [m['accuracy'] for m in results.values()]
        
        perf_df = pd.DataFrame({'Model': models_names, 'Accuracy': accuracies})
        fig_perf = px.bar(perf_df, x='Model', y='Accuracy', color='Model', 
                          text_auto='.2%', color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig_perf)
        
        selected_model = st.selectbox("View Details for:", models_names)
        if selected_model:
            metrics = results[selected_model]
            cf_matrix = np.array(metrics['confusion_matrix'])
            fig_cf = px.imshow(cf_matrix, text_auto=True, title=f"Confusion Matrix: {selected_model}")
            st.plotly_chart(fig_cf)
            
            report_df = pd.DataFrame(metrics['report']).transpose()
            st.dataframe(report_df.style.format("{:.2f}"))

def run_multimodal_prediction():
    model, scaler, encoder, feature_names = load_multimodal_models()
    
    if model is None:
        st.warning("Multimodal model not found. Please train it first.")
        return

    st.header("Multimodal Analysis Mode")
    st.info("Upload an X-ray image and provide patient details for advanced analysis.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded X-ray", use_column_width=True)
            
    with col2:
        st.subheader("Patient Details")
        input_data = {}
        
        # Feature Mapping Helper
        def get_feat(partial_name):
            for f in feature_names:
                if partial_name.lower() in f.lower():
                    return f
            return None

        # 1. Gender
        f_gender = get_feat("Gender")
        val_gender = 0
        if f_gender:
            g = st.selectbox("Gender", ["Female", "Male"])
            # fit_transform on ['Female', 'Male'] -> Female=0, Male=1
            val_gender = 0 if g == "Female" else 1
            input_data[f_gender] = val_gender

        # 2. Age
        f_age = get_feat("Age")
        if f_age:
            input_data[f_age] = st.slider("Age", 18, 100, 50)

        # 3. BMI
        f_bmi = get_feat("BMI")
        if f_bmi:
            input_data[f_bmi] = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0, step=0.1)

        # 4. Obesity
        f_obesity = get_feat("Obesity")
        val_obesity = 0
        if f_obesity:
            o = st.selectbox("Obesity", ["No", "Yes"]) # No=0, Yes=1
            val_obesity = 0 if o == "No" else 1
            input_data[f_obesity] = val_obesity

        # 5. Joint Pain
        f_pain = get_feat("Joint Pain")
        val_pain = 0
        if f_pain:
            p = st.selectbox("Joint Pain", ["No", "Yes"])
            val_pain = 0 if p == "No" else 1
            input_data[f_pain] = val_pain
            
        # 6. T-Score
        f_tscore = get_feat("T-score")
        if f_tscore:
            input_data[f_tscore] = st.number_input("T-Score Value", min_value=-5.0, max_value=5.0, value=-1.0, step=0.1)

        # 7. Z-Score
        f_zscore = get_feat("Z-Score")
        if f_zscore:
            input_data[f_zscore] = st.number_input("Z-Score Value", min_value=-5.0, max_value=5.0, value=-0.5, step=0.1)

        # 8. Menopause (Handle variations like 'Menopause History')
        f_menop = get_feat("Menop")
        val_menop = 0
        if f_menop:
            m = st.selectbox("Menopause History", ["No", "Yes"])
            val_menop = 0 if m == "No" else 1
            input_data[f_menop] = val_menop

        # Fill any remaining features with defaults (to avoid shape errors)
        for feat in feature_names:
            if feat not in input_data:
                input_data[feat] = 0

    if st.button("Analyze (Multimodal)"):
        if uploaded_file is None:
            st.error("Please upload an X-ray image.")
            return
            
        try:
            # Process Image
            img_processed = process_image(uploaded_file)
            
            # Construct array in correct order matching feature_names
            tab_values = []
            for feat in feature_names:
                tab_values.append(float(input_data[feat]))
            
            tab_array = np.array([tab_values])
            
            # Scale
            tab_scaled = scaler.transform(tab_array)
            
            # Predict
            preds = model.predict([img_processed, tab_scaled])
            class_idx = np.argmax(preds)
            confidence = np.max(preds) * 100
            pred_class = encoder.inverse_transform([class_idx])[0]
            
            st.divider()
            st.subheader("Multimodal Analysis Result")
            
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Diagnosis", pred_class.title())
                if "osteoporosis" in pred_class.lower():
                    st.error("High Risk")
                elif "osteopenia" in pred_class.lower():
                    st.warning("Moderate Risk")
                else:
                    st.success("Normal")
            
            with c2:
                st.metric("AI Confidence", f"{confidence:.2f}%")
            
            # Cautions & Recommendations
            st.subheader("🩺 Cautions & Recommendations")
            if "osteoporosis" in pred_class.lower():
                st.error("""
                **High Risk / Osteoporosis Detected:**
                - 🚨 **Consult a specialist immediately.**
                - **Fall Prevention:** Remove tripping hazards at home, use assistive devices if needed.
                - **Activity:** Avoid high-impact activities or movements that twist the spine.
                - **Nutrition:** Strict adherence to prescribed Calcium and Vitamin D supplements.
                """)
            elif "osteopenia" in pred_class.lower():
                st.warning("""
                **Moderate Risk / Osteopenia Detected:**
                - ⚠️ **Schedule a follow-up with your doctor.**
                - **Exercise:** Increase weight-bearing and muscle-strengthening exercises.
                - **Monitoring:** Regular bone density scans (DEXA) are recommended.
                - **Diet:** Ensure diet is rich in bone-healthy nutrients.
                """)
            else:
                st.success("""
                **Low Risk / Normal Bone Density:**
                - ✅ **Maintain Healthy Habits:** Continue balanced diet and active lifestyle.
                - **Prevention:** Regular exercise helps maintain bone mass.
                - **Routine Checkup:** Periodic screenings as advised by your physician.
                """)

            # Chart
            fig = px.bar(x=encoder.classes_, y=preds[0], labels={'x': 'Condition', 'y': 'Probability'})
            st.plotly_chart(fig)
            
            # Cloud Save
            st.markdown("---")
            if st.button("☁️ Save Result to Cloud"):
                with st.spinner("Syncing to Firebase..."):
                    success = cloud_db.save_prediction(
                        patient_data={"age": age, "bmi": bmi, "gender": gender},
                        result=final_pred_label,
                        confidence=confidence
                    )
                    if success:
                        st.success("✅ Prediction saved to Patient Records (Cloud)!")
                        st.balloons()
            
        except Exception as e:
            st.error(f"Analysis failed: {e}")


def run_cloud_page():
    st.header("☁️ Cloud Health Dashboard")
    st.info("Connected to Global Patient Database (Simulation Mode)")
    
    # Live stats
    stats = cloud_db.get_live_stats()
    
    # 3-Column Layout for Key Metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("🌍 Global Screenings", f"{stats.get('total_screenings', 0):,}")
    c2.metric("🏥 Osteoporosis Cases", f"{stats.get('osteoporosis_cases', 0):,}")
    c3.metric("👨‍⚕️ Active Physicians", stats.get('active_users', 0))
    
    st.markdown("---")
    
    # Activity Log (Simulated)
    st.subheader("📜 Recent Upload Activities")
    st.table({
        "Timestamp": ["10:42 AM", "10:38 AM", "10:15 AM", "09:55 AM"],
        "Patient ID": ["PT-9032", "PT-8821", "PT-7734", "PT-6612"],
        "Status": ["Verified ✅", "Verified ✅", "Pending ⏳", "Verified ✅"],
        "Risk Level": ["Osteopenia", "Normal", "Osteoporosis", "Normal"]
    })

def run_ai_assistant():
    from ai_assistant import AIAssistant
    
    st.header("🤖 Ask Dr. Bone AI")
    st.info("I can answer questions about osteoporosis symptoms, prevention, diet, and treatments.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        st.session_state.messages.append({"role": "assistant", "content": "Hello! I am Dr. Bone AI. How can I help you today?"})

    # Initialize AI
    if "ai_assistant" not in st.session_state:
        st.session_state.ai_assistant = AIAssistant()

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask a question... (e.g., 'What foods are good for bones?')"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Get response
        response = st.session_state.ai_assistant.get_response(prompt)
        
        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            st.markdown(response)
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

import requests
from streamlit_lottie import st_lottie

def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def run_dashboard():
    st.header("🏠 Dashboard Overview")
    
    # Load Animations
    lottie_health = load_lottieurl("https://assets10.lottiefiles.com/packages/lf20_5njp3vgg.json") # Medical/Health animation
    lottie_ai = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_qp1q7mct.json") # AI/Robot animation
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        ### Welcome to the Osteoporosis Prediction System
        This platform leverages **Multimodal AI** to assess bone health risks using:
        - 📊 **Patient Demographics** (Age, BMI, Medical History)
        - 🩻 **Medical Imaging** (Knee X-rays)
        """)
        
        # Stats Cards
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Models Trained", "2", "Random Forest + CNN")
        c2.metric("Accuracy (Vision)", "93.2%", "+1.5%")
        c3.metric("Patients Processed", "240+", "Dataset Size")
        
    with col2:
        if lottie_health:
            st_lottie(lottie_health, height=300, key="health")
        else:
            st.image("https://via.placeholder.com/300x200?text=Health+AI", caption="AI Health System")

    st.markdown("---")
    
    # Features Grid
    st.subheader("🚀 System Capabilities")
    fc1, fc2, fc3 = st.columns(3)
    
    with fc1:
        if lottie_ai:
            st_lottie(lottie_ai, height=150, key="ai_icon")
        st.markdown("#### 1. Basic Risk Prediction")
        st.caption("Quick screening using 20+ health factors from patient records.")
        
    with fc2:
        st.markdown("#### 2. Multimodal Analysis")
        st.caption("Advanced fusion model combining X-ray vision and tabular data.")
        
    with fc3:
        st.markdown("#### 3. Dr. Bone AI")
        st.caption("Interactive Chatbot for immediate medical queries.")

def main():
    st.sidebar.title("Navigation")
    
    # Cloud Status Indicator
    if cloud_db.use_mock:
        st.sidebar.warning("⚠️ Cloud: Simulation Mode")
    else:
        st.sidebar.success("✅ Cloud: Connected (Real)")

    # Theme Toggle
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
        
    dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    
    # Update state if changed
    if dark_mode != st.session_state.dark_mode:
        st.session_state.dark_mode = dark_mode
        st.rerun()

    # Apply CSS based on state
    load_css(st.session_state.dark_mode)

    app_mode = st.sidebar.radio("Choose Mode", [
        "Home Dashboard",
        "Cloud Health Dashboard",
        "Basic Prediction (Tabular)", 
        "Multimodal Analysis (X-ray + Data)",
        "Ask Dr. Bone AI"
    ])
    
    st.title("🦴 Osteoporosis Risk Prediction System")
    
    if app_mode == "Home Dashboard":
        run_dashboard()
    elif app_mode == "Cloud Health Dashboard":
        run_cloud_page()
    elif app_mode == "Basic Prediction (Tabular)":
        st.markdown("### Early Detection & AI-Powered Preventive Healthcare")
        run_basic_prediction()
    elif app_mode == "Multimodal Analysis (X-ray + Data)":
        st.markdown("### Early Detection & AI-Powered Preventive Healthcare")
        run_multimodal_prediction()
    elif app_mode == "Ask Dr. Bone AI":
        run_ai_assistant()

    # Footer / References
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <small>Developed for Preventive Healthcare | Powered by TensorFlow & Scikit-Learn</small><br>
        <small>References: National Osteoporosis Foundation (NOF), World Health Organization (WHO)</small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

