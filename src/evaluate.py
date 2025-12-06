"""
Model evaluation metrics
"""
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix)
import numpy as np

def evaluate_model(pipeline, X_test, y_test):
    """
    Compute comprehensive evaluation metrics
    
    Args:
        pipeline: fitted model
        X_test, y_test: test data
    
    Returns:
        dict with metrics
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }
    
    print("\n=== Model Performance (Test Set) ===")
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1 Score:  {metrics['f1']:.3f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.3f}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))
    
    # Simple calibration check
    avg_pred_proba = y_proba[y_test == 1].mean()
    actual_rate = y_test.mean()
    print(f"\nCalibration check (disease class):")
    print(f"  Average predicted probability: {avg_pred_proba:.3f}")
    print(f"  Actual disease rate: {actual_rate:.3f}")
    
    return metrics