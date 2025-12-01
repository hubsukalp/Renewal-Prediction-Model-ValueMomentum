import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# --- CONFIGURATION ---
NUM_FEATURES = [
    'tenure', 'MonthlyCharges', 'TotalCharges', 'Charges_Per_Tenure'
]

CAT_FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
    'PhoneService', 'MultipleLines', 'InternetService', 
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
    'TechSupport', 'StreamingTV', 'StreamingMovies', 
    'Contract', 'PaperlessBilling', 'PaymentMethod', 
    'ContractTenure' 
]

def load_and_engineer_features(filepath: str) -> pd.DataFrame:
    try:
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        
        # Cleaning
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df.dropna(inplace=True)

        # Feature Engineering
        df['Charges_Per_Tenure'] = df['TotalCharges'] / (df['tenure'] + 1)
        df['ContractTenure'] = df['Contract'] + "_" + df['tenure'].astype(str)
        df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
        
        return df
    except FileNotFoundError:
        print(f"❌ Error: File '{filepath}' not found.")
        exit()

def build_pipeline():
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer([
        ('num', num_pipeline, NUM_FEATURES),
        ('cat', cat_pipeline, CAT_FEATURES)
    ])

if __name__ == "__main__":
    # 1. Load
    df = load_and_engineer_features('customer_churn_data.csv')
    
    # 2. Split
    X = df.drop(['Churn', 'customerID'], axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Preprocess
    print("Preprocessing data...")
    preprocessor = build_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test) # Transform test set for evaluation

    # 4. SMOTE (Balance Data)
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)

    # 5. Train
    print("Training XGBoost Model...")
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train_resampled, y_train_resampled)

    # 6. Save
    joblib.dump(model, 'xgb_model.joblib')
    joblib.dump(preprocessor, 'preprocessor.joblib')
    
    # --- STEP 7: EVALUATE PERFORMANCE (New Section) ---
    print("\n" + "="*40)
    print("📊 MODEL PERFORMANCE REPORT")
    print("="*40)
    
    # Predict on Test Data (Real data, not synthetic)
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    
    # Calculate Metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"✅ Accuracy: {acc:.2%}")
    print(f"✅ AUC-ROC:  {auc:.2%}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40)
    print("Files saved successfully.")