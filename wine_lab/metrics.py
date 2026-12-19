from functools import partial

from sklearn.metrics import accuracy_score, f1_score


METRICS = {
    "accuracy": accuracy_score,
    "f1_macro": partial(f1_score, average="macro", zero_division=0),
}
