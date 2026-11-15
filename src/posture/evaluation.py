"""Score predictions the same way for every model: frame level and video level."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def evaluate(scores: pd.DataFrame) -> dict:
    """Macro F1, balanced accuracy and ROC-AUC, for frames and for whole videos.

    Scores needs one row per frame with video_id, label (1 = good form) and prob,
    the model's chance of good form. A video's prob is the mean of its frames' probs.
    """
    videos = scores.groupby("video_id").agg(label=("label", "first"), prob=("prob", "mean"))
    result = {}

    for level, table in [("frame", scores), ("video", videos)]:
        predicted = (table["prob"] >= 0.5).astype(int)

        result[f"{level}_f1"] = f1_score(table["label"], predicted, average="macro", zero_division=0)
        result[f"{level}_bal_acc"] = balanced_accuracy_score(table["label"], predicted)

        both_labels = table["label"].nunique() == 2

        result[f"{level}_auc"] = roc_auc_score(table["label"], table["prob"]) if both_labels else np.nan
    
    return result