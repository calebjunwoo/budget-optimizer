import json

import pandas as pd
import pytest

from budget_optimizer.cli import main


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    csv, truth = d / "weeks.csv", d / "truth.json"
    code = main(["simulate", "--out", str(csv), "--truth-out", str(truth), "--weeks", "104",
                 "--seed", "7"])
    assert code == 0
    return csv, truth


def test_simulate_writes_csv_and_truth(sim):
    csv, truth = sim
    frame = pd.read_csv(csv)
    assert len(frame) == 104 and "outcome" in frame.columns
    info = json.loads(truth.read_text())
    assert set(info["channels"]) == {"search", "social", "video"}
    assert info["channels"]["search"]["weight"] > 0


def test_fit_prints_each_channel(sim, capsys):
    assert main(["fit", "--csv", str(sim[0])]) == 0
    out = capsys.readouterr().out
    for name in ("search", "social", "video"):
        assert name in out


def test_allocate_prints_split_that_sums_to_budget(sim, capsys):
    code = main(["allocate", "--csv", str(sim[0]), "--budget", "300", "--max", "video=60"])
    out = capsys.readouterr().out
    assert code == 0
    split = {}
    in_split = False
    for line in out.splitlines():
        if line.startswith("recommended"):
            in_split = True
            continue
        if in_split and line.strip() and ":" in line:
            name, value = line.split(":")
            split[name.strip()] = float(value.split()[0])
        elif in_split and not line.strip():
            break
    assert sum(split.values()) == pytest.approx(300.0, abs=0.6)
    assert split["video"] <= 60.5


def test_allocate_with_lift_tests(sim, tmp_path, capsys):
    tests = tmp_path / "tests.json"
    tests.write_text(json.dumps([{
        "channel": "search", "spend_before": 50, "spend_after": 150,
        "incremental_outcome": 100.0, "se": 20.0}]))
    code = main(["allocate", "--csv", str(sim[0]), "--budget", "300",
                 "--lift-tests", str(tests)])
    assert code == 0
    assert "gain" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["fit", "--csv", "/nonexistent.csv"],
    ["allocate", "--csv", "/nonexistent.csv", "--budget", "100"],
    ["allocate", "--csv", "x.csv", "--budget", "100", "--min", "search"],
])
def test_bad_input_exits_2_without_traceback(argv, capsys):
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_infeasible_budget_exits_2(sim, capsys):
    assert main(["allocate", "--csv", str(sim[0]), "--budget", "100",
                 "--min", "search=80", "--min", "social=80"]) == 2
    assert "infeasible" in capsys.readouterr().err
