import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

@st.cache_resource
def load_model():
    model_path = 'models/bank_churn_xgboost_final.pkl'
    if not os.path.exists(model_path):
        st.error(f"❌ File not found: {model_path}")
        return None
    
    pipeline = joblib.load(model_path)
    return pipeline

pipeline = load_model()

st.set_page_config(page_title="Bank Churn Prediction", page_icon="🏦")

st.title("🏦 Bank Customer Churn Prediction")
st.markdown("Enter customer details to predict the risk of churn.")

st.sidebar.header("📝 Customer Information")

def user_input_features():
    credit_score = st.sidebar.slider('Credit Score', 300, 850, 600)
    geography = st.sidebar.selectbox('Geography', ('France', 'Germany', 'Spain'))
    gender = st.sidebar.selectbox('Gender', ('Female', 'Male'))
    age = st.sidebar.slider('Age', 18, 92, 40)
    tenure = st.sidebar.slider('Tenure (Years)', 0, 10, 3)
    balance = st.sidebar.number_input('Balance ($)', min_value=0.0, value=60000.0)
    num_of_products = st.sidebar.slider('Number of Products', 1, 4, 2)
    has_cr_card = st.sidebar.selectbox('Has Credit Card?', (1, 0), format_func=lambda x: 'Yes' if x == 1 else 'No')
    is_active_member = st.sidebar.selectbox('Is Active Member?', (1, 0), format_func=lambda x: 'Yes' if x == 1 else 'No')
    estimated_salary = st.sidebar.number_input('Estimated Salary ($)', min_value=0.0, value=50000.0)

    data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

st.subheader("Customer Data Summary")
st.write(input_df)

if st.button('🚀 Analyze Risk'):
    if pipeline:
        try:
            prediction = pipeline.predict(input_df)
            prediction_proba = pipeline.predict_proba(input_df)

            churn_prob = float(prediction_proba[0][1])
            
            st.divider()
            st.subheader("📊 Prediction Result")

            col1, col2 = st.columns(2)
            
            with col1:
                if churn_prob > 0.5:
                    st.error(f"### Prediction: CHURN 🚨")
                    st.write("This customer is likely to leave the bank.")
                else:
                    st.success(f"### Prediction: STAY ✅")
                    st.write("This customer is likely to stay.")

            with col2:
                st.metric(label="Churn Probability", value=f"{churn_prob:.2%}")
                st.progress(churn_prob)

            st.info("💡 **Recommendation:** " + 
                    ("Offer a loyalty program or rate discount immediately." if churn_prob > 0.5 else 
                     "Customer is stable. Consider cross-selling new products."))

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.write("Check if 'src' folder has __init__.py and features.py is correct.")
    else:
        st.warning("Model not loaded. Please check the model file path.")