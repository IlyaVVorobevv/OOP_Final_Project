import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from .data import load_data, validate_data
from .metrics import METRICS
from .models import make_model


@dataclass(frozen=True)
class Config:
    model: str = "logreg"
    metric: str = "f1_macro"
    seed: int = 42
    test_size: float = 0.2


class WineExperiment:
    def __init__(self, config: Config):
        self.config = config

    def run(self, output: Path) -> dict:
        report = {"dataset": "wine", "config": asdict(self.config)}
        try:
            result = self._evaluate()
        except ValueError as error:
            report.update(status="failed", value=None, error=str(error))
        else:
            report.update(status="success", **result)

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return report

    def _evaluate(self) -> dict:
        cfg = self.config
        if not 0 <= cfg.seed < 2**32:
            raise ValueError("seed должен быть целым числом от 0 до 4294967295")
        if cfg.metric not in METRICS:
            raise ValueError(f"Неизвестная метрика: {cfg.metric}")

        X, y = load_data()
        validate_data(X, y, cfg.test_size)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
        )

        model = make_model(cfg.model, cfg.seed)
        # Внутри Pipeline скейлер тоже увидит только train.
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = METRICS[cfg.metric](y_test, predictions)
        labels = np.sort(y.unique())

        return {
            "model_class": type(model.named_steps["model"]).__name__,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "value": float(score),
            "labels": labels.tolist(),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=labels
            ).tolist(),
        }
