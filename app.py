import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the saved model
@st.cache_resource
def load_model():
    return joblib.load('churn_model.pkl')

model = load_model()

st.set_page_config(page_title="Bank Customer Churn Intelligence", layout="wide")

st.title("🏦 Bank Customer Churn Risk Intelligence")
st.markdown("""
Predict customer churn probabilities and identify key risk drivers using Machine Learning.
""")

# Sidebar for User Input
st.sidebar.header("Customer Profile Input")

def user_input_features():
    geography = st.sidebar.selectbox("Geography", ("France", "Germany", "Spain"))
    gender = st.sidebar.selectbox("Gender", ("Male", "Female"))
    age = st.sidebar.slider("Age", 18, 100, 35)
    tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 5)
    credit_score = st.sidebar.number_input("Credit Score", 300, 850, 650)
    balance = st.sidebar.number_input("Account Balance ($)", 0.0, 250000.0, 50000.0)
    num_products = st.sidebar.selectbox("Number of Products", (1, 2, 3, 4))
    has_cr_card = st.sidebar.selectbox("Has Credit Card?", (1, 0))
    is_active = st.sidebar.selectbox("Is Active Member?", (1, 0))
    salary = st.sidebar.number_input("Estimated Salary ($)", 0.0, 200000.0, 75000.0)

    # Derived Features (Must match training logic)
    data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary,
        'BalanceSalaryRatio': balance / (salary + 1),
        'TenureByAge': tenure / (age + 1),
        'CreditScoreGivenAge': credit_score / (age + 1),
        'EngagementProductInteraction': is_active * num_products
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Main Display
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Churn Risk Analysis")
    prediction_proba = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    # Risk Score Gauge Logic
    risk_color = "green" if prediction_proba < 0.3 else "orange" if prediction_proba < 0.7 else "red"
    st.markdown(f"<h1 style='text-align: center; color: {risk_color};'>{prediction_proba:.2%}</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Churn Probability Score</p>", unsafe_allow_html=True)

    if prediction == 1:
        st.error("⚠️ High Risk: This customer is likely to churn.")
    else:
        st.success("✅ Low Risk: This customer is likely to stay.")

with col2:
    st.subheader("What-if Scenario Simulator")
    st.write("Adjust parameters to see how probability changes.")
    
    # Simulation: Impact of becoming an active member
    sim_df = input_df.copy()
    sim_df['IsActiveMember'] = 1 if input_df['IsActiveMember'].iloc[0] == 0 else 0
    sim_df['EngagementProductInteraction'] = sim_df['IsActiveMember'] * sim_df['NumOfProducts']
    
    sim_proba = model.predict_proba(sim_df)[0][1]
    diff = sim_proba - prediction_proba
    
    action_text = "activating the member" if sim_df['IsActiveMember'].iloc[0] == 1 else "deactivating the member"
    st.metric(label=f"Impact of {action_text}", value=f"{sim_proba:.2%}", delta=f"{diff:.2%}", delta_color="inverse")

# Feature Importance (Simplified Visualization)
st.divider()
st.subheader("Key Churn Drivers")
# Note: In a real app, pull pre-calculated importance from the model pipeline
importances = model.named_steps['classifier'].feature_importances_
# Combine feature names from preprocessor
ohe_features = list(model.named_steps['preprocessor'].transformers_[1][1].get_feature_names_out())
feature_names = [
    'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
    'EstimatedSalary', 'BalanceSalaryRatio', 'TenureByAge', 
    'CreditScoreGivenAge', 'EngagementProductInteraction'
] + ohe_features

feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

fig, ax = plt.subplots()
sns.barplot(x=feat_imp.values, y=feat_imp.index, ax=ax, palette="viridis")
ax.set_title("Top 10 Drivers of Customer Churn")
st.pyplot(fig)

st.sidebar.markdown("---")
st.sidebar.info("This tool assists bank managers in proactive retention by quantifying risk.")
