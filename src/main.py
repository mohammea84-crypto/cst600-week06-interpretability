"""
Main execution script for heart disease interpretability analysis
"""
import os
from data_load import load_heart_data, get_feature_names
from model_train import train_model
from evaluate import evaluate_model
from interpret import analyze_feature_importance, analyze_partial_dependence

def main():
    """Execute complete analysis pipeline"""
    
    print("="*60)
    print("Heart Disease Model Interpretability Analysis")
    print("="*60)
    
    # Create output directory
    os.makedirs('figures', exist_ok=True)
    
    # 1. Load data
    print("\n[1/4] Loading data...")
    X_train, X_test, y_train, y_test = load_heart_data()
    feature_names = list(X_train.columns)
    
    # 2. Train model
    print("\n[2/4] Training model...")
    pipeline = train_model(X_train, y_train)
    
    # 3. Evaluate model
    print("\n[3/4] Evaluating model...")
    metrics = evaluate_model(pipeline, X_test, y_test)
    
    # 4. Interpretability analysis
    print("\n[4/4] Performing interpretability analysis...")
    
    # Feature importance
    importance_results = analyze_feature_importance(
        pipeline, X_test, y_test, feature_names
    )
    
    # Partial dependence
    pdp_features = analyze_partial_dependence(
        pipeline, X_train, feature_names, importance_results['top_features']
    )
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
    print("\nKey findings:")
    print(f"1. Model ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"2. Top 3 features: {', '.join(importance_results['top_features'][:3])}")
    print(f"3. PDP analyzed for: {', '.join(pdp_features)}")
    print("\nFigures saved in figures/ directory:")
    print("  - feature_importance.png")
    print("  - pdp_plots.png")
    print("  - ice_plot.png")
    print("\n" + "="*60)

if __name__ == '__main__':
    main()