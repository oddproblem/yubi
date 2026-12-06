"""End-to-end check of the command-line entry point."""
import json

import pytest

from src.cli import main, parse_args


def test_cli_writes_outputs_with_options(tmp_path, capsys):
    main(["--seed", "3", "--comparables", "120", "--targets", "15",
          "--confidence", "0.9", "--out", str(tmp_path), "--quiet-warnings"])
    data = json.loads((tmp_path / "valuations.json").read_text())
    assert data["seed"] == 3
    assert data["n_comparables"] == 120
    assert data["n_illiquid_targets"] == 15 == len(data["valuations"])
    assert data["nominal_confidence_level"] == 0.9
    assert data["interval"] == "fair_value"
    assert (tmp_path / "comparables.csv").exists()
    assert "true_spread_bps" not in (tmp_path / "illiquid_bonds.csv").read_text()
    assert "Empirical 90% CI coverage" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--confidence", "1.5"], ["--targets", "0"], ["--interval", "x"]])
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
