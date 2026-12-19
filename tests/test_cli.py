import json
import sys

from main import main


def test_cli_default(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main() == 0
    report = json.loads((tmp_path / "artifacts/report.json").read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert "f1_macro" in capsys.readouterr().out


def test_cli_bad_split(tmp_path, monkeypatch, capsys):
    path = tmp_path / "error.json"
    monkeypatch.setattr(
        sys, "argv", ["main.py", "--test-size", "1", "--output", str(path)]
    )
    assert main() == 1
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error"] in capsys.readouterr().err
