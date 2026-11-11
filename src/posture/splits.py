# To be imported into the notebook
"""Person-level test set and cross-validation folds"""
import random

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# Participant splits
def make_person_splits(
        videos: pd.DataFrame, n_test: int, n_folds: int, seed: int
) -> pd.DataFrame:

    """
    Give every person exactly one place, either the test set or one fold
    
    Test people are drawn randomly from those who did both the exercises.
    The remaining are spread over the folds by StratifiedGroupKFold.

    Returns one row per person: person, split("test"/"train"), fold (-1 = test).
    """

    push_up_people = set(videos.loc[videos["exercise"] == "push_up", "person"])
    squat_people = set(videos.loc[videos["exercise"] == "squat", "person"])
    candidates = sorted(push_up_people & squat_people)  # Sort common candidates; sets have no fixed order

    test_people = random.Random(seed).sample(candidates, n_test)    # Test set

    rest = videos[~videos["person"].isin(test_people)]  # rest of the people not on test set
    labels = rest["exercise"] + "_" + rest["form"]  # Joins two text columns with exercise and form

    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splitter = folds.split(rest, labels, groups=rest["person"])

    rows = [{"person": person, "split": "test", "fold": -1} for person in test_people]
    for fold, (_, val_index) in enumerate(splitter):
        for person in rest["person"].iloc[val_index].unique():
            rows.append({"person": person, "split": "train", "fold": fold})

    return pd.DataFrame(rows).sort_values("person", ignore_index=True)