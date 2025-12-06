"""
Model training with scikit-learn Pipeline
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_model(random_state=42):
    """
    Build gradient boosting model with preprocessing pipeline
    
    Returns:
        Fitted pipeline
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        # In model_train.py, modify the model parameters:
        ('model', HistGradientBoostingClassifier(
            max_iter=50,        # Reduced from 100
            learning_rate=0.05, # Reduced from 0.1
            max_depth=3,        # Reduced from 5
            min_samples_leaf=20, # Added constraint
            random_state=random_state
        ))
    ])

    
    
    return pipeline

def train_model(X_train, y_train, random_state=42):
    """
    Train model on training data
    
    Args:
        X_train, y_train: training data
        random_state: for reproducibility
    
    Returns:
        Fitted pipeline
    """
    pipeline = build_model(random_state)
    pipeline.fit(X_train, y_train)
    
    print("Model trained successfully")
    print(f"Model type: {type(pipeline.named_steps['model']).__name__}")
    
    return pipeline