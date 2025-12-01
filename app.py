import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# 1. Page Configuration (Must be the first command)
st.set_page_config(
    page_title="Renewal Prediction AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Load Assets (Cached for speed)
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('xgb_model.joblib')
        preprocessor = joblib.load('preprocessor.joblib')
        return model, preprocessor
    except FileNotFoundError:
        return None, None

model, preprocessor = load_assets()

# --- Stop if model is missing ---
if model is None:
    st.error("⚠️ Model files not found.")
    st.warning("Please run `python train_model.py` first to generate the necessary files.")
    st.stop()

# --- CSS Styling for a Cleaner Look ---
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR: Organized Inputs ---
st.sidebar.title("🛡️ Customer Profile")
st.sidebar.markdown("ADJUST SETTINGS BELOW:")

# Section 1: Core Contract Info
with st.sidebar.expander("📝 Contract & Charges", expanded=True):
    contract = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
    tenure = st.slider('Tenure (Months)', 0, 72, 24)
    monthly_charges = st.number_input('Monthly Charges ($)', 0.0, 200.0, 70.0, step=0.5)
    total_charges = st.number_input('Total Charges ($)', 0.0, 10000.0, 1500.0, step=10.0)
    payment = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    paperless = st.selectbox('Paperless Billing', ['Yes', 'No'])

# Section 2: Services
with st.sidebar.expander("📡 Services & Tech", expanded=False):
    internet = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    phone = st.selectbox('Phone Service', ['Yes', 'No'])
    mult_lines = st.selectbox('Multiple Lines', ['Yes', 'No', 'No phone service'])
    online_sec = st.selectbox('Online Security', ['Yes', 'No', 'No internet service'])
    online_bkp = st.selectbox('Online Backup', ['Yes', 'No', 'No internet service'])
    dev_prot = st.selectbox('Device Protection', ['Yes', 'No', 'No internet service'])
    tech_sup = st.selectbox('Tech Support', ['Yes', 'No', 'No internet service'])
    stream_tv = st.selectbox('Streaming TV', ['Yes', 'No', 'No internet service'])
    stream_mov = st.selectbox('Streaming Movies', ['Yes', 'No', 'No internet service'])

# Section 3: Demographics
with st.sidebar.expander("busts in silhouette Demographics", expanded=False):
    gender = st.selectbox('Gender', ['Male', 'Female'])
    senior = st.selectbox('Senior Citizen', ['0', '1'], format_func=lambda x: "Yes" if x == '1' else "No")
    partner = st.selectbox('Partner', ['Yes', 'No'])
    dependents = st.selectbox('Dependents', ['Yes', 'No'])

# --- LOGIC: Process Input ---
def process_inputs():
    # Engineer Features (Matches training logic perfectly)
    charges_per_tenure = total_charges / (tenure + 1)
    contract_tenure = f"{contract}_{tenure}"
    
    data = {
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Charges_Per_Tenure': [charges_per_tenure],
        'gender': [gender],
        'SeniorCitizen': [senior],
        'Partner': [partner],
        'Dependents': [dependents],
        'PhoneService': [phone],
        'MultipleLines': [mult_lines],
        'InternetService': [internet],
        'OnlineSecurity': [online_sec],
        'OnlineBackup': [online_bkp],
        'DeviceProtection': [dev_prot],
        'TechSupport': [tech_sup],
        'StreamingTV': [stream_tv],
        'StreamingMovies': [stream_mov],
        'Contract': [contract],
        'PaperlessBilling': [paperless],
        'PaymentMethod': [payment],
        'ContractTenure': [contract_tenure]
    }
    return pd.DataFrame(data)

input_df = process_inputs()

# --- MAIN DASHBOARD LAYOUT ---
st.title("🛡️ Policy Renewal Prediction Model")
st.markdown("### Use Case #9: Value Momentum")
st.markdown("Real-time AI analysis of customer retention probability.")
st.divider()

# Create layout columns
col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("📊 Analysis Result")
    
    # Run Prediction Button
    if st.button('Predict Renewal Probability'):
        # 1. Transform Data
        processed_data = preprocessor.transform(input_df)
        
        # 2. Get Probability
        prob_churn = model.predict_proba(processed_data)[0][1]
        prob_renew = 1 - prob_churn
        
        # 3. Store in session state for the chart to access
        st.session_state['processed_data'] = processed_data
        st.session_state['prob_renew'] = prob_renew
        st.session_state['analyzed'] = True

    # Display Results (only if analyzed)
    if st.session_state.get('analyzed'):
        renewal_score = st.session_state['prob_renew']
        
        if renewal_score > 0.5:
            st.success("✅ **LIKELY TO RENEW**")
            st.metric(label="Renewal Probability", value=f"{renewal_score:.1%}", delta="Safe")
        else:
            st.error("⚠️ **AT RISK OF CHURN**")
            st.metric(label="Renewal Probability", value=f"{renewal_score:.1%}", delta="-High Risk")
            
        st.caption("Based on XGBoost Model (81.8% AUC)")

with col2:
    st.subheader("🧠 Explainable AI (Why?)")
    
    if st.session_state.get('analyzed'):
        with st.spinner("Calculating risk factors..."):
            try:
                # Calculate SHAP
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(st.session_state['processed_data'])
                
                # Create the plot
                # matplotlib=True creates a static image which avoids overlap issues
                fig = shap.force_plot(
                    explainer.expected_value, 
                    shap_values[0], 
                    feature_names=preprocessor.get_feature_names_out(),
                    matplotlib=True,
                    show=False
                )
                
                # Display smoothly
                st.pyplot(fig, bbox_inches='tight', use_container_width=True)
                plt.close(fig) # Clean up memory
                
                st.info("The **Red bars** push the risk UP (Bad). The **Blue bars** push the renewal chance UP (Good).")
            except Exception as e:
                st.warning("Could not render the explanation chart for this specific data point.")
    else:
        st.info("👈 Click 'Predict Renewal Probability' to see the risk factors here.")

st.divider()
st.markdown("**Tech Stack:** Python, XGBoost, Streamlit, SHAP")