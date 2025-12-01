# 🛡️ Renewal Prediction Model

**Project Type:** End-to-End Machine Learning & Explainable AI (XAI)  
**Domain:** Insurance / Customer Retention

---

## 👥 Team Members
* **Sukalp Warhekar**
* **Arnav Padole**
* **Aryavardhan Deshmukh**

---

## 📖 Project Overview
This solution addresses **Renewal Prediction Model**. The goal is to predict which policyholders are likely to renew their policies and which are at risk of churning. 

Unlike traditional "black-box" models, our solution prioritizes **Explainability**. We utilize **SHAP (SHapley Additive exPlanations)** to provide the business with clear reasons behind every prediction (e.g., "Customer is at risk because 'Monthly Charges' are too high relative to 'Tenure'").

## 🛠️ Tech Stack
* **Language:** Python 3.12+
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** XGBoost (Gradient Boosting), Scikit-Learn
* **Class Balancing:** SMOTE (Synthetic Minority Over-sampling Technique)
* **Explainability (XAI):** SHAP
* **User Interface:** Streamlit

* ---

## ⚙️ Architecture & Workflow

1.  **Data Ingestion:** Loading `customer_churn_data.csv`.
2.  **Feature Engineering:** Creating high-impact features like `Charges_Per_Tenure` and `ContractTenure` interaction.
3.  **Preprocessing:** * **RobustScaler** for numerical features (handles financial outliers).
    * **OneHotEncoder** for categorical variables.
4.  **Handling Imbalance:** Applied **SMOTE** to the training set to prevent bias towards the majority class.
5.  **Modeling:** Trained an **XGBoost Classifier** for high performance.
6.  **Deployment:** Interactive **Streamlit Dashboard** for real-time inference.

---

## 📊 Model Performance
The model was evaluated on an unseen test set (20% split):

| Metric | Score | Description |
| :--- | :--- | :--- |
| **AUC-ROC** | **~81.8%** | Excellent discrimination between Renew vs. Churn. |
| **Accuracy** | **~77.5%** | Robust baseline accuracy. |
| **Recall (Churn)** | **55%** | Identifies >50% of at-risk customers (High priority). |

---

## 🚀 How to Run Locally

Follow these steps to set up the project on your machine.

### 1. Prerequisites
Ensure you have Python installed. It is recommended to use a virtual environment.

### 2. Install Dependencies
```bash
pip install -r requirements.txt

### 3. Train the Model
Run the training script to process data and generate the model files (`.joblib`).
```bash
python train_model.py

### 4. Launch the Dashboard
Start the Streamlit app to view the UI.
```bash
python -m streamlit run app.py

---
