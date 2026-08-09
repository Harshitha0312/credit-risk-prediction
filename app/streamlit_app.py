import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳", layout="centered")

# ---------- Load model artifacts ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("credit_model.pkl")
    threshold = joblib.load("best_threshold.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, threshold, feature_columns

model, threshold, feature_columns = load_artifacts()

st.title("💳 Credit Risk Predictor")
st.write(
    "Estimate the likelihood a loan applicant will default, "
    "with a plain-language explanation of the key factors behind the prediction."
)
st.caption(
    "⚠️ Educational / portfolio project trained on the German Credit dataset (1000 records). "
    "Not intended for real lending decisions."
)

st.divider()

# ---------- Input form ----------
st.subheader("Applicant Details")

col1, col2 = st.columns(2)

with col1:
    checking_status = st.selectbox(
        "Checking account status",
        ["< 0 DM", "0-200 DM", ">= 200 DM", "no checking account"]
    )
    duration_months = st.slider("Loan duration (months)", 4, 72, 24)
    credit_history = st.selectbox(
        "Credit history",
        ["no credits/all paid", "all paid at this bank", "existing paid duly",
         "delay in past", "critical/other credits"]
    )
    purpose = st.selectbox(
        "Loan purpose",
        ["car(new)", "car(used)", "furniture/equipment", "radio/TV", "appliances",
         "repairs", "education", "retraining", "business", "other"]
    )
    credit_amount = st.number_input("Credit amount (DM)", min_value=250, max_value=20000, value=3000, step=100)
    savings_status = st.selectbox(
        "Savings account status",
        ["< 100 DM", "100-500 DM", "500-1000 DM", ">= 1000 DM", "unknown/none"]
    )
    employment_since = st.selectbox(
        "Employment duration",
        ["unemployed", "< 1 year", "1-4 years", "4-7 years", ">= 7 years"]
    )
    installment_rate_pct = st.slider("Installment rate (% of disposable income)", 1, 4, 2)

with col2:
    personal_status_sex = st.selectbox(
        "Personal status / sex",
        ["male:divorced", "female:divorced/married", "male:single",
         "male:married/widowed", "female:single"]
    )
    other_debtors = st.selectbox("Other debtors / guarantors", ["none", "co-applicant", "guarantor"])
    present_residence_since = st.slider("Years at current residence", 1, 4, 2)
    property_ = st.selectbox(
        "Property",
        ["real estate", "savings/life insurance", "car/other", "unknown/none"]
    )
    age = st.slider("Age", 18, 75, 35)
    other_installment_plans = st.selectbox("Other installment plans", ["bank", "stores", "none"])
    housing = st.selectbox("Housing", ["rent", "own", "for free"])
    existing_credits_count = st.slider("Number of existing credits at this bank", 1, 4, 1)
    job = st.selectbox(
        "Job type",
        ["unemployed/unskilled-nonres", "unskilled-resident", "skilled", "management/self-employed"]
    )
    num_dependents = st.slider("Number of dependents", 1, 2, 1)
    telephone = st.selectbox("Has telephone", ["yes", "none"])
    foreign_worker = st.selectbox("Foreign worker", ["yes", "no"])

st.divider()

if st.button("Predict Risk", type="primary", use_container_width=True):

    input_dict = {
        'checking_status': checking_status,
        'duration_months': duration_months,
        'credit_history': credit_history,
        'purpose': purpose,
        'credit_amount': credit_amount,
        'savings_status': savings_status,
        'employment_since': employment_since,
        'installment_rate_pct': installment_rate_pct,
        'personal_status_sex': personal_status_sex,
        'other_debtors': other_debtors,
        'present_residence_since': present_residence_since,
        'property': property_,
        'age': age,
        'other_installment_plans': other_installment_plans,
        'housing': housing,
        'existing_credits_count': existing_credits_count,
        'job': job,
        'num_dependents': num_dependents,
        'telephone': telephone,
        'foreign_worker': foreign_worker,
    }

    input_df = pd.DataFrame([input_dict])[feature_columns]

    risk_proba = model.predict_proba(input_df)[0, 1]
    prediction = "High risk of default" if risk_proba >= threshold else "Low risk (likely to repay)"

    st.subheader("Result")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        if risk_proba >= threshold:
            st.error(f"**{prediction}**")
        else:
            st.success(f"**{prediction}**")
    with col_b:
        st.metric("Predicted default probability", f"{risk_proba:.1%}")

    st.caption(f"Decision threshold used: {threshold:.2f} (tuned for lending cost-sensitivity, not the default 0.5)")

    # ---------- SHAP explanation ----------
    st.subheader("Why this prediction?")

    prep = model.named_steps['prep']
    xgb_model = model.named_steps['model']

    input_transformed = prep.transform(input_df)
    feature_names = prep.get_feature_names_out()

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(input_transformed)

    # Top contributing factors, plain language
    contrib = pd.Series(shap_values[0], index=feature_names).sort_values(key=abs, ascending=False).head(5)

    st.write("**Top factors behind this prediction:**")
    for feat, val in contrib.items():
        clean_name = feat.replace("num__", "").replace("cat__", "").replace("_", " ")
        direction = "⬆️ increased risk" if val > 0 else "⬇️ decreased risk"
        st.write(f"- **{clean_name}** — {direction} (impact: {val:+.3f})")

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=input_transformed[0],
        feature_names=list(feature_names)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(
        explanation, max_display=10, show=False)
    st.pyplot(fig, bbox_inches='tight')
    plt.close(fig)

    st.info(
        "This explanation shows which specific details pushed the prediction toward "
        "'risky' or 'safe' — the same kind of reasoning a loan officer would need to "
        "justify a real decision."
    )
