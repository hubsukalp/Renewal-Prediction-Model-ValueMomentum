# 🛡️ Renewal Prediction Model

### An End-to-End Machine Learning & Explainable AI (XAI) Project

---

## 👥 **Team Members**

* **Sukalp Warhekar**
* **Arnav Padole**
* **Aryavardhan Deshmukh**

---

## 📖 **Project Overview**

This project implements a **Renewal Prediction Model** for the insurance domain.
The objective is to predict whether a customer will **renew** their policy or is **likely to churn**.

Unlike traditional black-box ML systems, this solution emphasizes **Explainability** using **SHAP (SHapley Additive exPlanations)** to help business stakeholders understand *why* a prediction was made.
Example:
💬 *“Customer is at high risk because Monthly Charges are high relative to Tenure.”*

---

## 🛠️ **Tech Stack**

| Category             | Tools Used            |
| -------------------- | --------------------- |
| **Language**         | Python 3.12+          |
| **Data Processing**  | Pandas, NumPy         |
| **Machine Learning** | XGBoost, Scikit-Learn |
| **Class Balancing**  | SMOTE                 |
| **Explainable AI**   | SHAP                  |
| **Deployment/UI**    | Streamlit             |

---

## ⚙️ **Project Architecture & Workflow**

1. **Data Ingestion**

   * Load and inspect `customer_churn_data.csv`.

2. **Feature Engineering**

   * Create impactful derived features like:

     * `Charges_Per_Tenure`
     * Interaction features such as `ContractTenure`.

3. **Preprocessing**

   * **RobustScaler** for numerical outlier-prone financial features.
   * **OneHotEncoder** for categorical variables.

4. **Handling Imbalanced Data**

   * Apply **SMOTE** *only on the training set* to avoid bias towards the majority class.

5. **Model Training**

   * Train an **XGBoost Classifier** for optimal predictive performance.

6. **Explainability (XAI)**

   * Use **SHAP** to generate feature importance and per-customer explanations.

7. **Deployment**

   * Build an interactive **Streamlit dashboard** for real-time predictions and SHAP explanations.

---

## 📊 **Model Performance**

Evaluation done on a **20% unseen test set**.

| Metric             | Score      | Meaning                                                        |
| ------------------ | ---------- | -------------------------------------------------------------- |
| **AUC-ROC**        | **~81.8%** | Strong ability to distinguish Renew vs Churn                   |
| **Accuracy**       | **~77.5%** | Stable performance across classes                              |
| **Recall (Churn)** | **~55%**   | Captures more than half of at-risk customers (critical metric) |

---

## 🚀 **How to Run the Project Locally**

### **1. Clone the Repository**

```bash
git clone <repository-url>
cd renewal-prediction-model
```

### **2. Create & Activate Virtual Environment (Recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### **3. Install Dependencies**

```bash
pip install -r requirements.txt
```

### **4. Train the Model**

This will ingest data, preprocess it, apply SMOTE, train the XGBoost model, and save the final `.joblib` files.

```bash
python train_model.py
```

### **5. Launch the Streamlit Dashboard**

```bash
streamlit run app.py
```

Once launched, the browser will open the dashboard where you can:

* Upload inputs
* Generate predictions
* View SHAP explanations

---

## 📁 **Project Structure**

```
├── app.py                 # Streamlit UI
├── train_model.py         # Training pipeline
├── model.joblib           # Saved XGBoost model (after training)
├── preprocessor.joblib    # Scaler + Encoder pipeline
├── requirements.txt        # Dependencies
├── customer_churn_data.csv # Dataset
└── README.md               # Project Documentation
```

---

## 📝 **Key Features**

* End-to-end ML pipeline: ingestion → preprocessing → modeling → deployment
* Robust support for financial outliers
* SMOTE-based class balancing
* SHAP explainability for business clarity
* Streamlit dashboard for real-time predictions
* Production-ready folder structure

---
✅ A **proper GitHub commit message template**
Just tell me!
