from sklearn.metrics import roc_auc_score

def binary_auc(y_true, y_pred):
    """
    Calculate ROC-AUC score for binary classification.
    
    Args:
        y_true: True labels (0 or 1)
        y_pred: Predicted probabilities (0.0 to 1.0)
    
    Returns:
        float: ROC-AUC score (0.5 = random, 1.0 = perfect)
    """
    return float(roc_auc_score(y_true, y_pred))