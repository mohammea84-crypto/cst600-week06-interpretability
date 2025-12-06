"""
Interpretability analysis: feature importance, PDP, ICE
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

def analyze_feature_importance(pipeline, X_test, y_test, feature_names):
    """
    Compute model-specific and permutation importance
    
    Args:
        pipeline: fitted model
        X_test, y_test: test data
        feature_names: list of feature names
    
    Returns:
        dict with importance results
    """
    model = pipeline.named_steps['model']
    
    # Model-specific importance (tree-based)
    if hasattr(model, 'feature_importances_'):
        tree_importance = model.feature_importances_
        print("\n=== Tree-based Feature Importance ===")
        print("(Measures: total reduction in impurity/loss)")
    else:
        tree_importance = None
    
    # Permutation importance (model-agnostic, more reliable)
    perm_result = permutation_importance(
        pipeline, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    
    print("\n=== Permutation Importance (on test set) ===")
    indices = np.argsort(perm_result.importances_mean)[::-1]
    for i in indices[:5]:
        print(f"{feature_names[i]:20s}: {perm_result.importances_mean[i]:.4f} "
              f"± {perm_result.importances_std[i]:.4f}")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_idx = perm_result.importances_mean.argsort()
    ax.barh(range(len(sorted_idx)), perm_result.importances_mean[sorted_idx])
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feature_names[i] for i in sorted_idx])
    ax.set_xlabel('Permutation Importance')
    ax.set_title('Feature Importance (Permutation on Test Set)')
    plt.tight_layout()
    plt.savefig('figures/feature_importance.png', dpi=150)
    plt.close()
    
    return {
        'permutation': perm_result,
        'tree_based': tree_importance,
        'top_features': [feature_names[i] for i in indices[:5]]
    }

def analyze_partial_dependence(pipeline, X_train, feature_names, top_features):
    """
    Generate PDP and ICE plots for top features
    
    Args:
        pipeline: fitted model
        X_train: training data for PDP
        feature_names: list of feature names
        top_features: features to analyze (2-3 recommended)
    """
    # Select 2-3 clinically meaningful features
    features_to_plot = []
    feature_indices = []
    
    # Prioritize: age, cholesterol, max heart rate
    priority = ['age', 'chol', 'thalach', 'oldpeak', 'trestbps']
    for feat in priority:
        if feat in top_features[:5]:
            features_to_plot.append(feat)
            feature_indices.append(list(X_train.columns).index(feat))
            if len(features_to_plot) == 3:
                break
    
    # If less than 3, fill with top features
    for feat in top_features:
        if feat not in features_to_plot:
            features_to_plot.append(feat)
            feature_indices.append(list(X_train.columns).index(feat))
            if len(features_to_plot) == 3:
                break
    
    print(f"\n=== Partial Dependence Analysis ===")
    print(f"Features: {features_to_plot}")
    
    # PDP without ICE
    fig, ax = plt.subplots(figsize=(12, 4))
    display = PartialDependenceDisplay.from_estimator(
        pipeline, X_train, features_to_plot[:3],
        kind='average', ax=ax, grid_resolution=50
    )
    plt.suptitle('Partial Dependence Plots (Average Effect)', y=1.02)
    plt.tight_layout()
    plt.savefig('figures/pdp_plots.png', dpi=150)
    plt.close()
    
    # ICE for first feature (show heterogeneity)
    fig, ax = plt.subplots(figsize=(8, 6))
    display = PartialDependenceDisplay.from_estimator(
        pipeline, X_train, [features_to_plot[0]],
        kind='both', ax=ax, grid_resolution=50
    )
    plt.suptitle(f'PDP + ICE: {features_to_plot[0]} (Individual Conditional Expectation)', y=1.02)
    plt.tight_layout()
    plt.savefig('figures/ice_plot.png', dpi=150)
    plt.close()
    
    print("PDP and ICE plots saved")
    
    return features_to_plot