# Creditworthiness Prediction Using Machine Learning Techniques

## Project Overview
This project aims to predict an individual's creditworthiness using historical financial data and machine learning classification techniques.

The system analyzes financial attributes such as income, debt ratio, credit utilization, and repayment history to estimate the likelihood of an individual experiencing financial difficulties.

A Streamlit-based web application is developed to provide an interactive interface for credit risk prediction.

## Objectives
- Predict individual creditworthiness using machine learning.
- Perform data preprocessing and feature engineering.
- Analyze financial data through Exploratory Data Analysis (EDA).
- Train and compare multiple classification models.
- Evaluate model performance using standard classification metrics.
- Develop an interactive prediction application.

## Dataset Description
**Dataset:** Give Me Some Credit

**Dataset Size:** 120,000 records

The dataset contains financial attributes including:

- Age
- Monthly Income
- Debt Ratio
- Credit Utilization
- Number of Open Credit Lines
- Number of Late Payments
- Number of Dependents
- Payment History

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Algorithms

The following classification algorithms are implemented:

1. Logistic Regression
2. Random Forest
3. XGBoost Classifier

## Feature Engineering

Additional features are created from financial history to improve predictive performance.

- LatePaymentAnomaly
- TotalLatePayments
- HasLatePaymentHistory

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Additional evaluation outputs include:

- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Threshold Comparison

## Project Structure

```text
Creditworthiness-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│
├── models/
│   ├── best_threshold.json
│   ├── best_xgboost.pkl
│   ├── final_xgboost.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── threshold_optimized_xgboost.pkl
│   └── xgboost.pkl
│
├── reports/
│   ├── figures/
│   ├── graphs/
│   ├── final_model_metrics.csv
│   ├── final_model_evaluation.csv
│   └── model_comparison.csv
│
└── src/
    ├── data_preprocessing.py
    ├── eda.py
    ├── evaluate_model.py
    ├── feature_engineering.py
    ├── threshold_tuning.py
    ├── train_model.py
    ├── tune_model.py
    └── visualize_results.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/blessam2006-lab/Creditworthiness-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Creditworthiness-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Application Features

- Interactive financial data input.
- Credit risk prediction.
- Probability-based prediction.
- Machine learning model integration.
- User-friendly Streamlit interface.

## Project Repository

GitHub: https://github.com/blessam2006-lab/Creditworthiness-Prediction

## Disclaimer

This project is developed for educational and internship purposes. Predictions are experimental and should not be used as the sole basis for real-world financial decisions.