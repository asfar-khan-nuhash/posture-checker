"""Tests for the person-level split."""
import pandas as pd
import pytest

from posture.splits import make_person_splits


@pytest.fixture
def videos() -> pd.DataFrame:
    """
    Artificial catalogue that mimic the real catalogue, for test runs.
    
    People 1-12 did both exercises, person 13 only squats.
    """
    
    rows = [
        {"person": person, "exercise": exercise, "form": form}
        for person in range(1, 14)
        for exercise in ("push_up", "squat")
        for form in ("good", "bad")
        if not (person == 13 and exercise == "push_up")
    ]
    return pd.DataFrame(rows)


def test_every_person_has_exactly_one_place(videos):
    splits = make_person_splits(videos, n_test=3, n_folds=5, seed=0)
    assert splits["person"].is_unique
    assert set(splits["person"]) == set(videos["person"])

def test_test_set_has_the_right_size(videos):
    splits = make_person_splits(videos, n_test=3, n_folds=5, seed=0)
    assert (splits["split"] == "test").sum() == 3

def test_test_people_did_both_exercises(videos):
    for seed in range(20):
        splits = make_person_splits(videos, n_test=3, n_folds=5, seed=seed)
        assert 13 not in set(splits.loc[splits["split"] == "test", "person"])

def test_every_fold_is_used(videos):
    splits = make_person_splits(videos, n_test=3, n_folds=5, seed=0)
    assert set(splits.loc[splits["split"] == "train", "fold"]) == set(range(5))

def test_same_seed_gives_the_same_split(videos):
    first = make_person_splits(videos, n_test=3, n_folds=5, seed=0)
    second = make_person_splits(videos, n_test=3, n_folds=5, seed=0)
    pd.testing.assert_frame_equal(first, second)