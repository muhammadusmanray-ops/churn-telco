import streamlit as st
import joblib
import traceback

# Load the model directly for Streamlit Cloud Deployment
@st.cache_resource
def load_model():
    model = joblib.load('model.pkl')
    # Sklearn version mismatch fix
    if not hasattr(model, 'multi_class'):
        model.multi_class = 'auto'
    return model

model = load_model()

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📡", layout="wide")

st.title("📡 Telco Customer Churn Predictor")
st.markdown("Is dashboard ke zariye hum kisi bhi customer ki details daal kar check kar sakte hain ke wo hamari company chorh kar jayega ya nahi!")

st.divider()

# Creating 3 columns for better UI
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Demographics")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])

with col2:
    st.subheader("🌐 Services")
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])
    device_protection = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])

with col3:
    st.subheader("💳 Account Info")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    tenure = st.slider("Tenure (Months)", 0, 72, 1)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=50.0)

st.divider()

if st.button("🚀 Predict Churn Risk", use_container_width=True):
    # Encoding rules (assuming standard Label Encoding used during training)
    yes_no_map = {"No": 0, "Yes": 1}
    internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
    service_map = {"No": 0, "No internet service": 1, "Yes": 2}
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    payment_map = {"Bank transfer (automatic)": 0, "Credit card (automatic)": 1, "Electronic check": 2, "Mailed check": 3}
    multiple_lines_map = {"No": 0, "No phone service": 1, "Yes": 2}

    features = [
        0 if gender == "Female" else 1,
        yes_no_map[senior_citizen],
        yes_no_map[partner],
        yes_no_map[dependents],
        tenure,
        yes_no_map[phone_service],
        multiple_lines_map[multiple_lines],
        internet_map[internet_service],
        service_map[online_security],
        service_map[online_backup],
        service_map[device_protection],
        service_map[tech_support],
        service_map[streaming_tv],
        service_map[streaming_movies],
        contract_map[contract],
        yes_no_map[paperless_billing],
        payment_map[payment_method],
        monthly_charges,
        total_charges
    ]

    try:
        # Making Prediction directly using loaded model (No API needed)
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0][1] * 100
        
        st.markdown("### 📊 Prediction Result")
        if prediction == 1:
            st.error(f"🚨 **High Risk!** This customer is likely to CHURN (Leave the company).")
            st.metric(label="Churn Probability", value=f"{probability:.1f}%")
        else:
            st.success(f"✅ **Safe!** This customer will STAY with the company.")
            st.metric(label="Churn Probability", value=f"{probability:.1f}%")
            st.balloons()
            
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.write(traceback.format_exc())
