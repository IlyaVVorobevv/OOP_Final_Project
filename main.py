import argparse
import math
import sys
from pathlib import Path

from wine_lab.experiment import Config, WineExperiment
from wine_lab.metrics import METRICS
from wine_lab.models import PROTOTYPES


def main() -> int:
    parser = argparse.ArgumentParser(description="Классификация на датасете Wine")
    parser.add_argument("--model", choices=PROTOTYPES, default=Config.model)
    parser.add_argument("--metric", choices=METRICS, default=Config.metric)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--test-size", type=float, default=Config.test_size)
    parser.add_argument("--output", type=Path, default=Path("artifacts/report.json"))
    args = parser.parse_args()
    if not math.isfinite(args.test_size):
        parser.error("--test-size должен быть конечным числом")
    config = Config(
        model=args.model, metric=args.metric, seed=args.seed, test_size=args.test_size
    )

    try:
        report = WineExperiment(config).run(args.output)
    except OSError as error:
        print(f"Не удалось сохранить отчёт: {error}", file=sys.stderr)
        return 1

    print(f"Wine | {config.model} | seed={config.seed} | test_size={config.test_size}")
    print(f"Статус: {report['status']}")
    if report["status"] == "failed":
        print(report["error"], file=sys.stderr)
        return 1

    print(f"Train: {report['train_rows']} | Test: {report['test_rows']}")
    print(f"{config.metric}: {report['value']:.4f}")
    print(f"Отчёт: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
