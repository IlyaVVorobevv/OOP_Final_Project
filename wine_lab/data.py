from math import ceil

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    return load_wine(as_frame=True, return_X_y=True)


def validate_data(X: pd.DataFrame, y: pd.Series, test_size: float) -> None:
    if X.empty or y.empty:
        raise ValueError("Выборка пуста")
    if not X.index.equals(y.index):
        raise ValueError("Индексы признаков и ответов не совпадают")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Признаки должны быть числовыми")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("В данных есть пропуски")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("В признаках есть бесконечные значения")

    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("Нужно хотя бы два класса")
    if counts.min() < 2:
        raise ValueError("В каждом классе должно быть хотя бы два объекта")

    if not 0 < test_size < 1:
        raise ValueError("Доля тестовой выборки должна быть между 0 и 1")
    # sklearn округляет размер тестовой части вверх.
    n_test = ceil(len(y) * test_size)
    if min(n_test, len(y) - n_test) < len(counts):
        raise ValueError("В одной из выборок не хватит места для всех классов")
