import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from wine_lab.data import load_data
from wine_lab.experiment import Config, WineExperiment
from wine_lab.models import PROTOTYPES, make_model


@pytest.mark.parametrize(
    "model, expected_class",
    [("logreg", "LogisticRegression"), ("forest", "RandomForestClassifier")],
)
def test_reproducible_report(tmp_path, model, expected_class):
    config = Config(model=model, seed=17, test_size=0.3)
    experiment = WineExperiment(config)
    path = tmp_path / "reports" / "first.json"
    first = experiment.run(path)
    second = experiment.run(tmp_path / "second.json")

    assert first == second == json.loads(path.read_text(encoding="utf-8"))
    assert first["status"] == "success"
    assert first["config"] == asdict(config)
    assert first["model_class"] == expected_class
    assert (first["train_rows"], first["test_rows"]) == (124, 54)
    assert 0 <= first["value"] <= 1
    assert np.asarray(first["confusion_matrix"]).sum() == 54


def test_metric_switch(tmp_path):
    accuracy = WineExperiment(Config(metric="accuracy")).run(tmp_path / "a.json")
    f1 = WineExperiment(Config(metric="f1_macro")).run(tmp_path / "f.json")

    assert accuracy["confusion_matrix"] == f1["confusion_matrix"]
    matrix = np.array(f1["confusion_matrix"])
    correct = matrix.diagonal()
    assert accuracy["value"] == pytest.approx(correct.sum() / matrix.sum())
    per_class = 2 * correct / (matrix.sum(axis=0) + matrix.sum(axis=1))
    assert f1["value"] == pytest.approx(per_class.mean())


def test_independent_models():
    X, y = load_data()
    first = make_model("logreg", seed=1)
    second = make_model("logreg", seed=2)
    first.fit(X, y)

    assert first.named_steps["model"].random_state == 1
    assert second.named_steps["model"].random_state == 2
    for other in (second, PROTOTYPES["logreg"]):
        assert not hasattr(other.named_steps["scale"], "mean_")
        assert not hasattr(other.named_steps["model"], "coef_")


def test_only_train_reaches_fit(tmp_path, monkeypatch):
    cfg = Config(seed=19, test_size=0.3)
    X, y = load_data()
    X_train, _, y_train, _ = train_test_split(
        X, y, stratify=y, test_size=cfg.test_size, random_state=cfg.seed
    )
    expected = StandardScaler().fit_transform(X_train)
    scale_fit = StandardScaler.fit
    model_fit = LogisticRegression.fit
    calls = []

    def check_scale(self, X, *args, **kwargs):
        pd.testing.assert_frame_equal(X, X_train)
        calls.append("scale")
        return scale_fit(self, X, *args, **kwargs)

    def check_model(self, X, y, *args, **kwargs):
        np.testing.assert_allclose(X, expected)
        pd.testing.assert_series_equal(y, y_train)
        calls.append("model")
        return model_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", check_scale)
    monkeypatch.setattr(LogisticRegression, "fit", check_model)
    report = WineExperiment(cfg).run(tmp_path / "report.json")
    assert report["status"] == "success"
    assert calls == ["scale", "model"]


def test_invalid_data_stops_experiment(tmp_path, monkeypatch):
    X, y = load_data()
    X.iloc[0, 0] = np.nan
    monkeypatch.setattr("wine_lab.experiment.load_data", lambda: (X, y))
    path = tmp_path / "error.json"
    report = WineExperiment(Config()).run(path)

    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["value"] is None
    assert "пропуски" in report["error"]
