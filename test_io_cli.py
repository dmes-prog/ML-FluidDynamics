import numpy as np
import pytest

from mlfluiddynamics import CASES, load_csv, save_csv, simulate
from mlfluiddynamics.cli import main


def test_csv_round_trip(tmp_path):
    x, u, _ = simulate(CASES["couette"], (1.0,), n=10)
    path = tmp_path / "m.csv"
    save_csv(path, x, u)
    x2, u2 = load_csv(path)
    assert np.allclose(x, x2) and np.allclose(u, u2)


def test_semicolon_delimiter_and_header(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("y;u\n0;0.0\n0.5;1.0\n1;2.0\n", encoding="utf-8")
    x, u = load_csv(path)
    assert x.tolist() == [0.0, 0.5, 1.0] and u.tolist() == [0.0, 1.0, 2.0]


def test_headerless_file(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("0,1\n1,3\n", encoding="utf-8")
    x, u = load_csv(path)
    assert x.tolist() == [0.0, 1.0] and u.tolist() == [1.0, 3.0]


def test_non_numeric_data_is_reported(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("y,u\n0,abc\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two numeric columns"):
        load_csv(path)


def test_cli_ranks_a_file(tmp_path, capsys):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (0.8,), n=40, noise=0.003, rng=1, length=0.025)
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--top", "2"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    header = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["rank", "case"])
    assert lines[header + 2].split()[1] == "hagen_poiseuille"


def test_cli_plot(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    x, u, _ = simulate(CASES["couette"], (1.0,), n=30, noise=0.003, rng=1)
    csv_path, png = tmp_path / "m.csv", tmp_path / "fit.png"
    save_csv(csv_path, x, u)
    assert main([str(csv_path), "--plot", str(png)]) == 0
    assert png.stat().st_size > 1000


def test_cli_reports_errors(tmp_path, capsys):
    assert main([str(tmp_path / "missing.csv")]) == 1
    assert "error" in capsys.readouterr().err


def test_cli_lists_cases(capsys):
    assert main(["--list-cases"]) == 0
    assert "hagen_poiseuille" in capsys.readouterr().out


def test_cli_requires_a_file(capsys):
    assert main([]) == 2
