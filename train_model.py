import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# 1. Load Data (Assuming Churn_Modelling.csv exists)
# For this example, we generate a placeholder structure
def load_and_preprocess():
    # In a real scenario: df = pd.read_csv('Churn_Modelling.csv')
    # Let's assume the data follows the provided schema
    df = pd.read_csv('European_Bank.csv')

    # 2. Feature Engineering
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['TenureByAge'] = df['Tenure'] / (df['Age'] + 1)
    df['CreditScoreGivenAge'] = df['CreditScore'] / (df['Age'] + 1)
    df['EngagementProductInteraction'] = df['IsActiveMember'] * df['NumOfProducts']

    # 3. Drop non-informative features
    features = [
        'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
        'BalanceSalaryRatio', 'TenureByAge', 'CreditScoreGivenAge', 'EngagementProductInteraction'
    ]
    X = df[features]
    y = df['Exited']

    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Preprocessing Pipeline
    numeric_features = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
        'EstimatedSalary', 'BalanceSalaryRatio', 'TenureByAge', 
        'CreditScoreGivenAge', 'EngagementProductInteraction'
    ]
    categorical_features = ['Geography', 'Gender']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # 6. Model Development (Random Forest)
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    model_pipeline.fit(X_train, y_train)
    
    # Save the model
    joblib.dump(model_pipeline, 'churn_model.pkl')
    print("Model trained and saved successfully.")

if __name__ == "__main__":
    load_and_preprocess()
