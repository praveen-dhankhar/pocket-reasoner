import pytest

from pocket_reasoner.data import load_ids, problem_ids

N_TRAIN, N_TEST = 7473, 1319


def _check(ids, n, upper):
    assert len(ids) == n
    assert ids == sorted(set(ids))  # sorted, no duplicates
    assert 0 <= ids[0] and ids[-1] < upper


def test_split_files():
    _check(load_ids("val"), 500, N_TRAIN)
    _check(load_ids("test500"), 500, N_TEST)
    _check(load_ids("test200"), 200, N_TEST)
    assert set(load_ids("test200")) <= set(load_ids("test500"))


def test_train_excludes_val():
    train = problem_ids("train", "all", N_TRAIN)
    assert len(train) == N_TRAIN - 500
    assert not set(train) & set(load_ids("val"))


def test_val200_is_first_200_of_val():
    assert problem_ids("train", "val200", N_TRAIN) == load_ids("val")[:200]


def test_subset_must_match_split():
    with pytest.raises(ValueError):
        problem_ids("test", "val", N_TEST)
