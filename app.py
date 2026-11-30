"""Streamlit app: enter a customer's details and get their churn risk."""
import streamlit as st

from churn_service.model import THRESHOLD, score_customer

st.set_page_config(page_title="Customer churn risk", page_icon="📉")  # must be the first Streamlit call

st.title("Customer churn risk")
st.caption(
    "Logistic regression trained on the IBM Telco churn dataset. "
    f"Customers at or above {THRESHOLD:.0%} predicted risk are flagged for the retention offer."
)

YES_NO = ["Yes", "No"]

st.subheader("Account")
c1, c2 = st.columns(2)
tenure = c1.number_input("Tenure (months)", min_value=0, max_value=120, value=8)
contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
monthly = c1.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=75.0, step=0.5)
total = c2.number_input(
    "Total charges ($)", min_value=0.0, max_value=20000.0,
    value=float(round(tenure * monthly, 2)), step=10.0,
    help="Defaults to tenure x monthly charges; change it if you know the real figure.",
)
payment = c1.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
paperless = c2.selectbox("Paperless billing", YES_NO)

st.subheader("Services")
c1, c2 = st.columns(2)
phone = c1.selectbox("Phone service", YES_NO)
lines = c2.selectbox("Multiple lines", YES_NO) if phone == "Yes" else "No phone service"
internet = c1.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

ADDONS = [
    ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
    ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
    ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies"),
]
addons = {}
if internet == "No":
    addons = {key: "No internet service" for key, _ in ADDONS}
else:
    cols = st.columns(3)
    for i, (key, label) in enumerate(ADDONS):
        addons[key] = cols[i % 3].selectbox(label, YES_NO, index=1)

st.subheader("Customer")
c1, c2, c3, c4 = st.columns(4)
gender = c1.selectbox("Gender", ["Female", "Male"])
senior = c2.selectbox("Senior citizen", YES_NO, index=1)
partner = c3.selectbox("Partner", YES_NO, index=1)
dependents = c4.selectbox("Dependents", YES_NO, index=1)

customer = {
    "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner, "Dependents": dependents, "tenure": int(tenure),
    "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
    **addons,
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": float(monthly), "TotalCharges": float(total),
}

result = score_customer(customer)
prob = result["churn_probability"]

st.divider()
st.metric("Predicted churn probability", f"{prob:.1%}")
st.progress(min(max(prob, 0.0), 1.0))
if result["above_threshold"]:
    st.error(f"Above the {THRESHOLD:.0%} threshold: flag this customer for the retention offer.")
else:
    st.success(f"Below the {THRESHOLD:.0%} threshold: no retention offer.")
st.caption(
    "The threshold comes from stated cost assumptions (12 months of retained revenue, 30% offer "
    "success, $60 per offer), not measured values. The probability is a prediction, not a certainty."
)