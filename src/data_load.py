"""
Data loading module for heart disease dataset
"""
import pandas as pd
from sklearn.model_selection import train_test_split

def load_heart_data(filepath='data/raw/heart.csv', test_size=0.2, random_state=42):
    """
    Load and split heart disease dataset
    
    Args:
        filepath: path to heart.csv
        test_size: proportion for test set
        random_state: for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(filepath)
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Stratified split to maintain class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    print(f"Class distribution - 0: {(y==0).sum()}, 1: {(y==1).sum()}")
    
    return X_train, X_test, y_train, y_test

def get_feature_names():
    """Return feature names with clinical meanings"""
    return {
        'age': 'Age (years)',
        'sex': 'Sex (1=male, 0=female)',
        'cp': 'Chest pain type',
        'trestbps': 'Resting BP (mm Hg)',
        'chol': 'Cholesterol (mg/dl)',
        'fbs': 'Fasting blood sugar > 120',
        'restecg': 'Resting ECG',
        'thalach': 'Max heart rate',
        'exang': 'Exercise induced angina',
        'oldpeak': 'ST depression',
        'slope': 'ST segment slope',
        'ca': 'Major vessels',
        'thal': 'Thalassemia'
    }