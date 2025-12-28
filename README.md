# Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Library](https://img.shields.io/badge/Library-Scikit--Learn%20%7C%20XGBoost-orange)
![App](https://img.shields.io/badge/App-Streamlit-FF4B4B)

An end-to-end machine learning project for predicting customer churn in the banking sector, focusing on **business impact, interpretability, and deployment readiness**.

---

## Business Problem

Customer churn directly impacts bank profitability due to lost customer lifetime value and increased acquisition costs.  
This project aims to **proactively identify customers who are likely to churn**, enabling the bank to deploy targeted and cost-efficient retention strategies before churn occurs.

---

## Project Overview

This project applies machine learning techniques to analyze customer demographics, account information, and behavioral indicators in order to predict churn probability.

**Key Highlights:**
- **End-to-End Pipeline:** From raw data processing to an interactive Streamlit-based application
- **Imbalanced Data Handling:** Managed a ~1:4 churn ratio using scale_pos_weight in **XGBoost**
- **Business-Driven Optimization:** Model selection based on Recall–Precision trade-offs rather than accuracy alone
- **Model Interpretability:** Integrated **SHAP** to explain individual predictions
- **Deployment Ready:** Interactive web application built with **Streamlit**

---

## Dataset

The dataset consists of anonymized bank customer records with the following categories:

- **Demographics:** Age, Gender, Geography  
- **Account Information:** Balance, Tenure, Number of Products  
- **Behavioral Indicators:** IsActiveMember, HasCrCard  
- **Target Variable:** `Exited`  
  - `1` = Customer churned  
  - `0` = Customer retained  

---

## Tech Stack

- **Language:** Python  
- **Data Manipulation:** Pandas, NumPy  
- **Visualization:** Matplotlib, Seaborn  
- **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn  
- **Model Explanation:** SHAP  
- **Web Application:** Streamlit  
- **Model Serialization:** Joblib  

---

## Model Performance

Multiple models were evaluated, including Logistic Regression, Random Forest, and XGBoost.  
The final selected model is **Tuned XGBoost**.

| Model | Recall (Churners) | Precision (Churners) | F1-Score |
|------|----------------------|------------------------------|---------|
| **XGBoost (Final Selected)** | **72%** | **57%** | **0.64** |
| Random Forest (Baseline) | 63% | 61% | 0.62 |
| Random Forest (Low Threshold) | 81% | 42% | 0.55 |
| XGBoost (Low Threshold) | 87% | 39% | 0.54 |

---

## Model Selection Rationale

Rather than maximizing a single metric, model selection was guided by **business cost considerations**:

- **False Negatives:** Missing a churner leads to lost lifetime value
- **False Positives:** Unnecessary retention campaigns increase operational costs

The selected XGBoost model with a threshold of **0.5** provides the best operational balance:
- Captures approximately **72% of at-risk customers**
- Maintains a **57% precision**, keeping retention efforts targeted and cost-efficient

---

## Interpretability (SHAP)

To ensure transparency and trust, **SHAP (SHapley Additive exPlanations)** was used to explain model predictions.

![SHAP Plot](assets/shap_plot.png)
*(Note: Replace with your actual image path)*

**Key drivers of customer churn identified by the model:**

1.  **Number of Products:** This is the most critical feature.
    * Customers with **exactly 2 products** (`cat__NumOfProducts_2`) are significantly **less likely to churn** (strong negative SHAP values).
    * Conversely, having only 1 product increases churn risk.
2.  **Age:** There is a strong positive correlation between age and churn risk. **Older customers** are much more likely to leave the bank compared to younger ones.
3.  **Member Activity:** Active members (`num__IsActiveMember`) show a lower probability of churn, highlighting the importance of customer engagement.
4.  **Geography:** Customers in **Germany** (`cat__Geography_Germany`) exhibit a higher baseline risk of churn compared to other regions.

These insights can be directly translated into business strategies, such as **promoting a second product to single-product users** or **creating retention campaigns specifically for older demographics.**

---

## Project Structure

```text
BANK-CHURN/
├── data/                # Raw and processed datasets
├── models/              # Saved model files (.pkl)
├── notebooks/           # Jupyter Notebooks for experimentation
│   ├── 01_EDA.ipynb
│   ├── 02_Pipeline_Development.ipynb
│   └── 03_Model_Evaluation.ipynb
├── src/                 # Custom source code
│   ├── __init__.py
│   ├── features.py      # Custom Feature Engineering Classes
│   └── preprocess.py    # Preprocessing Pipeline Functions
├── app.py               # Streamlit Web Application
├── requirements.txt     # Dependencies
└── README.md            # Project documentation
```

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/ceeguypun/bank-churn-prediction.git
cd bank-churn-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Web Application

```bash
streamlit run app.py
```

---

## 📸 Screenshots

### Web Application Interface
![App UI](assets/app_ui.png)

---

## Limitations & Future Improvements

- The current model does not incorporate temporal behavioral features (e.g. transaction trends or activity changes over time).
- Retention cost is assumed to be equal for all customers, which may not reflect real-world customer value differences.
- The dataset does not include Customer Lifetime Value (CLV) or revenue-related features.

**Future Improvements:**
- Apply cost-sensitive learning to explicitly minimize business loss.
- Integrate Customer Lifetime Value (CLV) into model optimization and decision thresholds.
- Add time-series or trend-based behavioral features.
- Explore dynamic thresholding based on campaign budget constraints.

---

## Conclusion

This project demonstrates how machine learning can be effectively applied to a real-world banking problem by balancing predictive performance, interpretability, and business impact.  
Rather than optimizing for accuracy alone, the final solution focuses on capturing high-risk churn customers while controlling operational costs.

With model explainability through **SHAP** and deployment via **Streamlit**, the system is designed to be transparent, actionable, and ready for real-world application.
