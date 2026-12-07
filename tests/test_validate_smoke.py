import importlib.util
from pathlib import Path


def test_validate_script_prints_one_row_per_scenario(capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate.py"
    spec = importlib.util.spec_from_file_location("validate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--runs", "2", "--seed", "1", "--n-boot", "4"]) == 0
    rows = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("| ")]
    assert len(rows) == len(module.SCENARIOS) + 1
