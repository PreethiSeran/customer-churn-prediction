# Customer Churn Prediction & Analysis Dashboard

An end-to-end data analytics project that predicts telecom customer churn
and visualizes key churn drivers through an interactive dashboard.

## 🎯 Project Overview

Customer churn (customers leaving a service) is one of the most costly
problems for subscription-based businesses. This project analyzes customer
account, demographic, and billing data to:

- Identify which factors most strongly predict churn
- Build and compare machine learning models to predict churn risk
- Visualize churn patterns through an interactive dashboard
- Provide a simple "what-if" tool to estimate churn risk for a given customer profile

## 🗂️ Project Structure

```
customer-churn-prediction/
├── data/
│   └── generate_data.py      # Generates the synthetic customer dataset
├── src/
│   ├── preprocess.py         # Data cleaning, encoding, train/test split
│   ├── train_model.py        # Trains & compares Logistic Regression and Random Forest
│   └── evaluate.py           # EDA charts + confusion matrix
├── dashboard/
│   └── app.py                 # Streamlit dashboard (overview + churn predictor)
├── outputs/                   # Generated charts + saved model (created on run)
├── requirements.txt
└── README.md
```

## 📊 Dataset

The dataset used here is **synthetically generated** (see `data/generate_data.py`)
to reflect realistic telecom customer attributes — tenure, contract type,
monthly/total charges, internet & phone service, tech support, and more —
with churn probability modeled on realistic business patterns (e.g., month-to-month
contracts and short tenure correlate with higher churn).

Generating the data as part of the pipeline (rather than using a static public
CSV) keeps the entire analysis reproducible and self-contained.

## ⚙️ How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the dataset**
   ```bash
   python data/generate_data.py
   ```

3. **Train the models**
   ```bash
   python src/train_model.py
   ```
   This trains a Logistic Regression and a Random Forest model, compares
   them on accuracy, F1-score, and ROC-AUC, and saves the best-performing
   model to `outputs/best_model.pkl`.

4. **Generate EDA charts & confusion matrix**
   ```bash
   python src/evaluate.py
   ```

5. **Launch the interactive dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```

## 🔍 Key Insights

- **Contract type** is the strongest predictor of churn — month-to-month
  customers churn at a significantly higher rate than customers on
  one- or two-year contracts.
- **Tenure** matters: customers within their first 12 months are at
  the highest risk of leaving.
- **Higher monthly charges** combined with a lack of tech support or
  online security add-ons further increase churn likelihood.

## 🛠️ Tools & Skills Used

- **Python** (Pandas, NumPy) for data generation and manipulation
- **scikit-learn** for feature encoding, model training, and evaluation
- **Matplotlib / Seaborn** for exploratory data visualization
- **Streamlit** for building an interactive analytics dashboard

## 📌 Future Improvements

- Add hyperparameter tuning (GridSearchCV) for both models
- Add SHAP values for explainable AI on individual predictions
- Deploy the dashboard on Streamlit Community Cloud
