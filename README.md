# 🛡️ FraudShield — ML-Based Credit Card Fraud Detection

A machine learning web application that detects fraudulent credit card transactions in real-time using **Random Forest** and **XGBoost**, with **SMOTE** to handle class imbalance.

## 🚀 Live Demo
> Deploy free on [Streamlit Cloud](https://streamlit.io/cloud)

## 📌 Features
- Upload real credit card transaction CSV data
- Handles severe class imbalance using SMOTE oversampling
- Train Random Forest or XGBoost model with one click
- Visual reports: Confusion Matrix, ROC Curve, Feature Importance
- Real-time fraud prediction on new transactions
- Shows Accuracy, AUC Score, Precision & Recall

## 🛠️ Tech Stack
| Tool | Purpose |
|---|---|
| Python | Core language |
| Streamlit | Web UI |
| Scikit-learn | Random Forest, preprocessing |
| XGBoost (GradientBoosting) | Alternative model |
| Imbalanced-learn | SMOTE oversampling |
| Pandas & NumPy | Data processing |
| Matplotlib & Seaborn | Visualizations |

## 📂 Dataset
- **Kaggle:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions | 492 fraud cases (0.17%)
- Features: V1–V28 (PCA), Amount, Time, Class

## ⚙️ Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/fraudshield.git
cd fraudshield

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud
1. Push repo to GitHub
2. Go to share.streamlit.io
3. Select repo → set `app.py` as main file
4. Click Deploy!

## 👨‍💻 Author
**Ranjeet Abhigyan**
M.Tech – AI & Data Science, IIIT Bhagalpur
[LinkedIn](#) | [GitHub](#)
