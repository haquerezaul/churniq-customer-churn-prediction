# ChurnIQ — Customer Churn Prediction & Retention Analytics

A Machine Learning project that predicts customer churn using historical telecom customer data and provides an interactive dashboard built with Streamlit.

## Overview

Customer churn occurs when customers discontinue a company's services. ChurnIQ uses machine learning to identify customers who may be at risk of leaving, helping businesses understand customer behaviour and explore retention opportunities.

## Problem Statement

Telecom companies face challenges retaining customers. This project explores historical customer information to identify patterns associated with churn and predict whether a customer is likely to leave.

## Dataset

- Dataset: IBM Telco Customer Churn
- Records: 7,043 customers
- Original features: 20 input/target columns
- Target variable: `Churn` (Yes/No)

## Exploratory Data Analysis

Key observations:

- Month-to-month customers had a churn rate of approximately 42.71%.
- Customers with 0–12 months of tenure had a churn rate of approximately 47.44%.
- Customers who churned had higher average monthly charges than customers who stayed.

These observations represent associations in the dataset, not proof of causation.

## Machine Learning Workflow

1. Data understanding and cleaning
2. Exploratory Data Analysis
3. Feature and target separation
4. Train-test split (80:20)
5. Numerical feature scaling
6. Categorical feature encoding
7. Model training and evaluation

## Models Evaluated

- Logistic Regression
- Balanced Logistic Regression
- Random Forest Classifier

### Model Comparison

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% |
| Balanced Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% |
| Random Forest | 77.00% | 55.87% | 63.64% | 59.50% |

Balanced Logistic Regression was selected as the current candidate because it achieved the highest churn recall among the evaluated models.

## Application Features

- Customer overview dashboard
- Churn distribution visualisation
- Contract-based churn analysis
- Individual customer churn prediction
- Estimated churn probability
- Model performance comparison
- Dynamic confusion matrix

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Run Locally

Clone the repository:

```bash
git clone https://github.com/haquerezaul/churniq-customer-churn-prediction.git
cd churniq-customer-churn-prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Limitations

- Predictions are based on historical telecom customer data.
- Model performance may differ on new customer populations.
- Predicted probabilities have not yet been independently calibrated.
- Churn predictions do not establish the causes of customer churn.
- Further validation and threshold optimisation are required before real-world deployment.

## Future Improvements

- Probability calibration and decision threshold optimisation
- Customer risk segmentation
- Model explainability
- Dashboard enhancements
- Deployment and monitoring

## Live Demo

Try ChurnIQ here:

https://churniq-customer-churn-prediction-kreb9jrtuxauwc993ynyhr.streamlit.app/

## Author

**Rezaul Haque**

GitHub: https://github.com/haquerezaul

---

*ChurnIQ is an educational and portfolio project developed to demonstrate practical machine learning, data analysis, and dashboard development.*
