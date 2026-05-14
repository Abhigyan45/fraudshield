import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import io
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title  { font-size:2.2rem; font-weight:700; color:#1F4E79; text-align:center; }
    .subtitle    { font-size:1rem; color:#555; text-align:center; margin-bottom:1.5rem; }
    .fraud-box   { background:#FFDADA; padding:14px; border-radius:10px; color:#c0392b; font-size:1.2rem; font-weight:bold; text-align:center; }
    .safe-box    { background:#D4EFDF; padding:14px; border-radius:10px; color:#1e8449; font-size:1.2rem; font-weight:bold; text-align:center; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🛡️ FraudShield — Credit Card Fraud Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">ML-powered real-time fraud detection using Random Forest & XGBoost with SMOTE balancing</p>', unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Model Settings")
model_choice   = st.sidebar.selectbox("Select Model", ["Random Forest", "XGBoost (Gradient Boosting)"])
test_size      = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2)
use_smote      = st.sidebar.checkbox("Apply SMOTE (Handle Imbalance)", value=True)
st.sidebar.markdown("---")
st.sidebar.markdown("**📥 Expected CSV Columns:**")
st.sidebar.code("V1..V28, Amount, Time, Class\n(Class: 0=Legit, 1=Fraud)")

# ─── Sample Data Generator ────────────────────────────────────────────────────
def generate_sample_data(n=500):
    np.random.seed(42)
    n_fraud  = int(n * 0.02)
    n_legit  = n - n_fraud
    legit    = pd.DataFrame(np.random.randn(n_legit, 28),  columns=[f"V{i}" for i in range(1, 29)])
    fraud    = pd.DataFrame(np.random.randn(n_fraud,  28) * 2 + 1, columns=[f"V{i}" for i in range(1, 29)])
    legit["Amount"]  = np.random.uniform(1,  500, n_legit)
    legit["Time"]    = np.random.uniform(0, 172800, n_legit)
    legit["Class"]   = 0
    fraud["Amount"]  = np.random.uniform(1, 2000, n_fraud)
    fraud["Time"]    = np.random.uniform(0, 172800, n_fraud)
    fraud["Class"]   = 1
    return pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)

# ─── File Upload ──────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📂 Upload Credit Card CSV (or use sample data)", type=["csv"])
if uploaded_file is None:
    st.info("No file uploaded. Using generated sample dataset.")
    df = generate_sample_data(500)
else:
    df = pd.read_csv(uploaded_file)

st.success(f"✅ Loaded {len(df):,} transactions | Fraud: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")

with st.expander("📋 Preview Raw Data"):
    st.dataframe(df.head(20), use_container_width=True)

# ─── Summary Metrics ──────────────────────────────────────────────────────────
st.markdown("### 📊 Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{len(df):,}")
c2.metric("Fraudulent",         f"{df['Class'].sum():,}")
c3.metric("Legitimate",         f"{(df['Class']==0).sum():,}")
c4.metric("Fraud Rate",         f"{df['Class'].mean()*100:.2f}%")

st.markdown("---")

# ─── Train Model ──────────────────────────────────────────────────────────────
feature_cols = [c for c in df.columns if c != "Class"]
X = df[feature_cols].fillna(0)
y = df["Class"]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=42, stratify=y)

if use_smote and y_train.sum() > 0:
    smote          = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

if model_choice == "Random Forest":
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
else:
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)

with st.spinner("🔄 Training model... please wait"):
    model.fit(X_train, y_train)

y_pred      = model.predict(X_test)
y_prob      = model.predict_proba(X_test)[:, 1]
accuracy    = (y_pred == y_test).mean() * 100
auc_score   = roc_auc_score(y_test, y_prob)
report_dict = classification_report(y_test, y_pred, output_dict=True)

st.markdown("### 🎯 Model Performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy",  f"{accuracy:.2f}%")
m2.metric("AUC Score", f"{auc_score:.4f}")
m3.metric("Precision (Fraud)", f"{report_dict.get('1', {}).get('precision', 0):.2f}")
m4.metric("Recall (Fraud)",    f"{report_dict.get('1', {}).get('recall', 0):.2f}")

# ─── Visualizations ───────────────────────────────────────────────────────────
st.markdown("### 📈 Visual Analysis")
tab1, tab2, tab3 = st.tabs(["📉 Confusion Matrix", "📊 ROC Curve", "🔍 Feature Importance"])

with tab1:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_ylabel("Actual")
    axes[0].set_xlabel("Predicted")

    class_data = pd.DataFrame(report_dict).T.iloc[:2][["precision","recall","f1-score"]]
    class_data.index = ["Legitimate","Fraud"]
    class_data.plot(kind="bar", ax=axes[1], color=["#3498db","#2ecc71","#e74c3c"])
    axes[1].set_title("Precision / Recall / F1 by Class")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab2:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#1F4E79", lw=2, label=f"ROC Curve (AUC = {auc_score:.4f})")
    ax.plot([0,1],[0,1], color="gray", linestyle="--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab3:
    if hasattr(model, "feature_importances_"):
        fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(8, 5))
        fi.plot(kind="barh", ax=ax, color="#1F4E79")
        ax.invert_yaxis()
        ax.set_title("Top 15 Feature Importances")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ─── Real-Time Prediction ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔮 Real-Time Fraud Prediction")
st.markdown("Enter transaction details below to check if it is fraudulent:")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    amount = col1.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=1.0)
    time   = col2.number_input("Time (seconds from first)", min_value=0.0, value=50000.0)
    v1     = col3.number_input("V1 Feature", value=0.0)

    col4, col5, col6 = st.columns(3)
    v2 = col4.number_input("V2 Feature", value=0.0)
    v3 = col5.number_input("V3 Feature", value=0.0)
    v4 = col6.number_input("V4 Feature", value=0.0)

    submitted = st.form_submit_button("🔍 Check Transaction", use_container_width=True)

if submitted:
    input_data = np.zeros((1, len(feature_cols)))
    feat_map = {"Amount": amount, "Time": time, "V1": v1, "V2": v2, "V3": v3, "V4": v4}
    for feat, val in feat_map.items():
        if feat in feature_cols:
            input_data[0, feature_cols.index(feat)] = val
    input_scaled  = scaler.transform(input_data)
    prediction    = model.predict(input_scaled)[0]
    probability   = model.predict_proba(input_scaled)[0][1] * 100

    if prediction == 1:
        st.markdown(f'<div class="fraud-box">🚨 FRAUD DETECTED! Confidence: {probability:.1f}%</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="safe-box">✅ LEGITIMATE TRANSACTION — Fraud Probability: {probability:.1f}%</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("<center>Built with ❤️ using Python, Streamlit, Scikit-learn | Ranjeet Abhigyan</center>", unsafe_allow_html=True)
