import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pv_soiling.cli import main
from pv_soiling.data import Plant, read_csv, write_csv
from pv_soiling.simulate import simulate


def test_csv_round_trip(tmp_path):
    log, _ = simulate(days=40, seed=1, faults=0)
    log.power[30] = np.nan
    write_csv(log, tmp_path / "a.csv")
    back = read_csv(tmp_path / "a.csv")
    assert back.start == log.start
    np.testing.assert_allclose(back.power, log.power, atol=1e-3)


def test_missing_hours_become_nan(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("timestamp,poa_wm2,temp_air_c,power_kw\n2025-01-01T10:00,500,20,40\n2025-01-02T10:00,500,20,41\n")
    log = read_csv(f)
    assert len(log.poa) == 48
    assert np.isfinite(log.power).sum() == 2


@pytest.mark.parametrize("text, message", [
    ("timestamp,power_kw\n", "missing column"),
    ("timestamp,poa_wm2,temp_air_c,power_kw\n", "no data rows"),
    ("timestamp,poa_wm2,temp_air_c,power_kw\n2025-01-01T10:00,1,1,1\n2025-01-01T10:30,1,1,1\n", "duplicate"),
])
def test_bad_csv_is_reported(tmp_path, capsys, text, message):
    f = tmp_path / "bad.csv"
    f.write_text(text)
    assert main(["analyze", str(f), "--kwp", "10", "--ac-limit", "8", "--strings", "2"]) == 2
    assert message in capsys.readouterr().err


def test_demo_then_analyze_its_csv(tmp_path, capsys):
    assert main(["demo", "--bootstrap", "5", "--out", str(tmp_path)]) == 0
    first = capsys.readouterr().out
    assert "Simulated truth" in first
    ET.parse(tmp_path / "chart.svg")
    assert main(["analyze", str(tmp_path / "plant.csv"), "--kwp", "100", "--ac-limit", "85",
                 "--strings", "10", "--bootstrap", "0", "--rain", "0.9", "--out", str(tmp_path / "b")]) == 0
    assert "Dust loss" in (tmp_path / "b" / "report.md").read_text()


def test_plant_validation():
    with pytest.raises(ValueError):
        Plant(kwp=0)
