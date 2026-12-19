from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROTOTYPES = {
    "logreg": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "forest": Pipeline([
        ("model", RandomForestClassifier(n_estimators=150, n_jobs=1)),
    ]),
}


def make_model(name: str, seed: int) -> Pipeline:
    if name not in PROTOTYPES:
        raise ValueError(f"Неизвестная модель: {name}")
    # У каждого запуска свои параметры и обученные объекты.
    model = clone(PROTOTYPES[name])
    return model.set_params(model__random_state=seed)
