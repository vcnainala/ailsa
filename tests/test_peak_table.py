"""Peak table, formula check, scored HMBC peaks and known parts, on the spectra in ``data/``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ailsa.analysis.correlations import FEATURES, load_model, read_correlations, score
from ailsa.analysis.formula_check import check_formula
from ailsa.analysis.peak_table import (
    Carbon,
    PeakTable,
    build_peak_table,
    clean_dept,
    find_experiments,
    turned,
)
from ailsa.cli.main import cli
from ailsa.lsd.blocks import BlockError, add_blocks

DATA = Path(__file__).resolve().parents[1] / "data"


def table_of(rows: list[tuple[float, float, list[float], list[int]]]) -> PeakTable:
    carbons = [Carbon(i, p, s, h, o, ["HSQC"]) for i, (p, s, h, o) in enumerate(rows, 1)]
    return PeakTable(carbons, [], "", {"HSQC": "3"}, True, 0.0, [], [], [])


def test_every_carbon_of_an_edited_hsqc_data_set() -> None:
    # C12H12O5: 12 different carbons in THF, whose own signals are far stronger
    table = build_peak_table(DATA / "PSP", 12)
    first = [c.h_options[0] for c in table.carbons]
    assert [round(c.ppm) for c in table.carbons] == [
        171, 166, 163, 137, 131, 131, 129, 120, 118, 113, 64, 63,
    ]  # fmt: skip
    assert first == [0, 0, 0, 1, 2, 1, 1, 1, 1, 0, 2, 2]
    assert {d.reason for d in table.dropped} >= {"solvent"}


def test_dept_decides_and_quaternary_residues_do_not_count() -> None:
    table = build_peak_table(DATA / "Ibuprofen", 13)
    got = {round(c.ppm, 1): c.h_options[0] for c in table.carbons}
    assert got[180.6] == got[140.8] == got[137.0] == 0
    assert got[129.4] == got[127.3] == 1
    assert got[45.0] == 2 and got[22.4] == 3


def test_inverse_pulse_programs_are_recognised() -> None:
    found = find_experiments(DATA / "Ibuprofen")
    assert found["HSQC"].name == "6" and found["HMBC"].name == "7"


def test_a_dept_residue_is_small_against_its_own_carbon_line() -> None:
    lines = [(20.0, 100.0), (30.0, 100.0), (40.0, 100.0), (50.0, 100.0)]
    dept = [(20.0, 60.0), (30.0, -55.0), (40.0, 58.0), (50.0, 4.0)]
    assert clean_dept(dept, lines) == dept[:3]


def test_a_spectrum_phased_the_other_way_round_is_turned() -> None:
    marks, protons = [(128.0, -5.0), (15.0, -3.0), (60.0, 4.0)], {128.0: [7.2], 15.0: [0.9]}
    assert turned(marks, protons) == -1.0
    assert turned([(p, -h) for p, h in marks], protons) == 1.0


def test_formula_check_on_measured_spectra() -> None:
    table = build_peak_table(DATA / "PSP")
    assert check_formula("C12H12O5", table).verdict == "no conflict found"
    small = check_formula("C8H8O3", table)
    assert small.verdict == "conflict"
    assert [f.check for f in small.findings if f.result == "conflict"][0] == "carbon count"


def test_formula_check_single_findings() -> None:
    alkyl = table_of([(30.0 + i, 100.0, [1.5], [2]) for i in range(6)])
    results = {f.check: f.result for f in check_formula("C6H12O", alkyl).findings}
    assert results["oxygen"] == "conflict" and results["carbon count"] == "fits"
    assert check_formula("C6H11", alkyl).verdict == "conflict"  # odd: an ion or a wrong formula
    assert check_formula("C6H12", alkyl).verdict == "no conflict found"
    flat = table_of([(120.0 + i, 100.0, [7.0], [1]) for i in range(6)])
    results = {f.check: f.result for f in check_formula("C6H14", flat).findings}
    assert results["unsaturation"] == "conflict" and results["hydrogen count"] == "conflict"


def test_impurity_lines_do_not_raise_the_carbon_count() -> None:
    rows = [(30.0 + i, 100.0, [1.5], [2]) for i in range(6)]
    rows += [(60.0 + i, 20.0, [3.5], [2]) for i in range(5)]
    assert check_formula("C6H12", table_of(rows)).verdict == "no conflict found"


def test_scored_peaks_leave_out_the_one_bond_peak() -> None:
    table = build_peak_table(DATA / "PSP", 12)
    peaks = read_correlations(DATA / "PSP", table)
    assert peaks and all(0 <= p.score <= 1 for p in peaks)
    assert [p.score for p in peaks] == sorted((p.score for p in peaks), reverse=True)
    assert not any(len(p.carbons) == 1 and p.carbons[0] in p.protons for p in peaks)
    ids = {c.id for c in table.carbons}
    assert all(set(p.carbons) | set(p.protons) <= ids for p in peaks)


def test_model_walks_its_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_model()["features"] == FEATURES
    model = {"trees": [[0, 1.0, -2.0, 2.0], [1, 0.5, 0.0, 1.0]]}
    monkeypatch.setattr("ailsa.analysis.correlations.load_model", lambda: model)
    assert score([0.5, 0.0]) == pytest.approx(1 / (1 + np.exp(2)))
    assert score([1.5, 0.9]) == pytest.approx(1 / (1 + np.exp(-3)))


RING = """\
; "bond_constraints": ["1 7"], "cosy_equiv_pairs": [],
MULT 1 C 2 0 ; 140.0
MULT 2 C 2 1 ; 130.0
MULT 3 C 2 1 ; 129.0
MULT 4 C 2 1 ; 128.0
MULT 5 C 2 1 ; 127.0
MULT 6 C 2 1 ; 126.0
MULT 7 C 3 3 ; 21.0
HSQC 2 2
HSQC 3 3
HSQC 4 4
HSQC 5 5
HSQC 6 6
HSQC 7 7
BOND 1 7
COSY 2 3
HMBC 1 3
DUPL 2
EXIT
"""


def test_blocks_add_only_missing_bonds_and_keep_the_inventory_true() -> None:
    result = add_blocks(RING, [[1, 2, 3, 4, 5, 6]], [])
    assert result.already == [(2, 3)] and len(result.added) == 5
    lines = result.text.splitlines()
    assert lines.index("BOND 1 2") > lines.index("HMBC 1 3")
    assert lines.index("BOND 1 6") < lines.index("DUPL 2")
    bonds = lines[0].split(": ", 1)[1].split("], ")[0] + "]"
    assert sorted(json.loads(bonds)) == ["1 2", "1 6", "1 7", "3 4", "4 5", "5 6"]


@pytest.mark.parametrize(
    ("rings", "chains", "message"),
    [
        ([[1, 2, 9]], [], "no MULT"),
        ([[1, 2, 2]], [], "twice"),
        ([[1, 2]], [], "too few"),
        ([], [[2, 7, 3]], "fixed bonds"),
    ],
)
def test_blocks_that_cannot_exist_are_refused(
    rings: list[list[int]], chains: list[list[int]], message: str
) -> None:
    with pytest.raises(BlockError, match=message):
        add_blocks(RING, rings, chains)


@pytest.mark.skipif(shutil.which("lsd") is None, reason="LSD not installed")
def test_lsd_accepts_the_file_with_a_block(tmp_path: Path) -> None:
    text = add_blocks(RING, [[1, 2, 3, 4, 5, 6]], []).text
    (tmp_path / "c.lsd").write_text(text)
    subprocess.run(["lsd", "c.lsd"], cwd=tmp_path, stdin=subprocess.DEVNULL, timeout=20)
    assert (tmp_path / "c.sol").read_text().rstrip().endswith("0")
    assert "OUTLSD" in (tmp_path / "c.sol").read_text()


def test_commands(tmp_path: Path) -> None:
    run = CliRunner().invoke
    args = [str(DATA / "PSP"), "--formula", "C12H12O5", "--format", "json"]
    table = json.loads(run(cli, ["analyze", "peak-table", *args]).stdout)
    assert len(table["carbons"]) == 12 and table["correlations"]
    assert {"id", "ppm", "h_options", "evidence", "doubtful"} <= set(table["carbons"][0])
    report = json.loads(run(cli, ["analyze", "formula-check", *args]).stdout)
    assert report["verdict"] == "no conflict found"
    source, target = tmp_path / "compound.lsd", tmp_path / "blocks.lsd"
    source.write_text(RING)
    command = ["lsd", "blocks", str(source), "--ring", "1,2,3,4,5,6", "-o", str(target)]
    assert run(cli, command).exit_code == 0
    assert source.read_text() == RING and "BOND 5 6" in target.read_text()
    assert run(cli, command).exit_code == 1  # never overwrites


def test_each_step_can_be_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AILSA_OFF", "formula-check, hmbc-scores,blocks")
    run = CliRunner().invoke
    args = [str(DATA / "PSP"), "--formula", "C12H12O5", "--format", "json"]
    off = run(cli, ["analyze", "formula-check", *args])
    assert off.exit_code == 0 and json.loads(off.stdout) == {"switched_off": "formula-check"}
    table = json.loads(run(cli, ["analyze", "peak-table", *args]).stdout)
    assert len(table["carbons"]) == 12 and table["correlations"] == []
    source, target = tmp_path / "c.lsd", tmp_path / "b.lsd"
    source.write_text(RING)
    run(cli, ["lsd", "blocks", str(source), "--ring", "1,2,3", "-o", str(target)])
    assert not target.exists()
