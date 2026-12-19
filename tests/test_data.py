import numpy as np
import pandas as pd
import pytest

from wine_lab.data import load_data, validate_data


@pytest.fixture
def sample():
    X = pd.DataFrame({"alcohol": [12.0, 12.5, 13.2, 13.4, 12.8, 13.0]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    return X, y


def test_wine_is_valid():
    X, y = load_data()
    validate_data(X, y, 0.25)
    assert X.shape == (178, 13)
    assert y.nunique() == 3


def test_empty_data():
    with pytest.raises(ValueError, match="пуста"):
        validate_data(pd.DataFrame(), pd.Series(dtype=int), 0.25)


def test_wrong_label_order(sample):
    X, y = sample
    with pytest.raises(ValueError, match="Индексы"):
        validate_data(X, y[::-1], 0.25)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_features(sample, value):
    X, y = sample
    X.iloc[0, 0] = value
    with pytest.raises(ValueError, match="пропуски|бесконечные"):
        validate_data(X, y, 0.4)


def test_missing_label(sample):
    X, y = sample
    with pytest.raises(ValueError, match="пропуски"):
        validate_data(X, y.mask(y.index == 2), 0.4)


@pytest.mark.parametrize("labels", [[0] * 6, [0, 0, 0, 0, 0, 1]])
def test_too_few_examples(sample, labels):
    X, _ = sample
    with pytest.raises(ValueError, match="класс"):
        validate_data(X, pd.Series(labels), 0.4)


@pytest.mark.parametrize("size", [0, 1, 0.1, 0.9])
def test_impossible_split(sample, size):
    X, y = sample
    with pytest.raises(ValueError, match="выбор"):
        validate_data(X, y, size)
