# File: competition/evaluate.py

import pandas as pd
import sys
from metrics import binary_auc

def main(pred_path, label_path):
    """
    Evaluate predictions against true labels.
    
    Args:
        pred_path: Path to predictions.csv
        label_path: Path to test_labels.csv (from GitHub Secret)
    """
    # Load predictions and labels
    preds = pd.read_csv(pred_path).sort_values("id")
    labels = pd.read_csv(label_path).sort_values("id")

    # Merge on ID to ensure alignment
    merged = labels.merge(preds, on="id", how="inner")
    
    # Critical validation: all labels must have predictions
    if len(merged) != len(labels):
        raise ValueError("ID mismatch between predictions and labels")

    # Calculate score
    score = binary_auc(merged["y_true"], merged["y_pred"])
    
    # Output in format GitHub Actions can parse
    print(f"SCORE={score:.8f}")

if __name__ == "__main__":
    # Called from command line: python evaluate.py predictions.csv labels.csv
    main(sys.argv[1], sys.argv[2])