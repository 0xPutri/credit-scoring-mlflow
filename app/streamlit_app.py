import streamlit as st
import pandas as pd
import mlflow
import numpy as np

mlflow.set_tracking_uri("http://127.0.0.1:5000/")

st.title("Form Input Data Kredit")

credit_mix = st.selectbox("Credit Mix", ["Good", "Bad", "Standard"])
payment_min = st.selectbox("Payment of Min Amount", ["Yes", "No"])
payment_behavior = st.selectbox("Payment Behaviour", [
    "Low_spent_Small_value_payments",
    "High_spent_Large_value_payments"
])

age = st.number_input("Age", min_value=18, max_value=100, value=23)
num_bank_accounts = st.number_input("Number of Bank Accounts", min_value=0, value=3)
num_credit_card = st.number_input("Number of Credit Cards", min_value=0, value=4)
interest_rate = st.number_input("Interest Rate (%)", min_value=0, max_value=100, value=3)
num_of_loan = st.number_input("Number of Loans", min_value=0, value=4)
delay_from_due_date = st.number_input("Delay from Due Date (days)", min_value=0, value=3)
num_of_delayed_payment = st.number_input("Number of Delayed Payments", min_value=0, value=7)
changed_credit_limit = st.number_input("Changed Credit Limit (%)", value=11.27)
num_credit_inquiries = st.number_input("Number of Credit Inquiries", min_value=0, value=5)
outstanding_debt = st.number_input("Outstanding Debt ($)", value=809.98)
monthly_inhand_salary = st.number_input("Monthly Inhand Salary ($)", value=1824.80)
monthly_balance = st.number_input("Monthly Balance ($)", value=186.26)
amount_invested_monthly = st.number_input("Amount Invested Monthly ($)", value=236.64)
total_emi_per_month = st.number_input("Total EMI per Month ($)", value=49.50)
credit_history_age = st.number_input("Credit History Age (months)", min_value=0, value=216)

if st.button("Simpan & Tampilkan Data"):
    credit_mix_encoded = {"Bad": 1, "Standard": 2, "Good": 3}[credit_mix]
    payment_min_encoded = {"No": 0, "Yes": 1}[payment_min]
    payment_behavior_encoded = {"Low_spent_Small_value_payments": 0, 
                                "High_spent_Large_value_payments": 1}[payment_behavior]
    
    age_normalized = (age - 18) / (100 - 18)

    input_data = {
        'Age': [age_normalized],
        'Credit_Mix': [credit_mix_encoded], 
        'Payment_of_Min_Amount': [payment_min_encoded],
        'Payment_Behaviour': [payment_behavior_encoded],
        'pc1_1': [0.0],
        'pc1_2': [0.0],
        'pc1_3': [0.0], 
        'pc1_4': [0.0],
        'pc1_5': [0.0],
        'pc2_1': [0.0],
        'pc2_2': [0.0]
    }
    
    df = pd.DataFrame(input_data)

    st.write("### ✅ Data Yang Dimasukkan (dalam format model):")
    st.dataframe(df)

    try:
        model = mlflow.pyfunc.load_model("models:/credit-scoring/1")
        
        prediction_result = model.predict(df)
        
        st.write("### ✅ Hasil Prediksi:")
        st.success(f"Prediksi: {prediction_result}")
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memuat model atau melakukan prediksi: {str(e)}")
        st.error("Pastikan server MLflow sedang berjalan dan model credit-scoring versi 1 telah terdaftar.")
        st.error("Kemungkinan besar model mengharapkan nilai-nilai PCA yang tidak bisa kita buat tanpa file preprocessing.")