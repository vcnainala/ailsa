"""Does the molecular formula fit the spectra? A report made before the first run, not a decision.

Every finding states two numbers from the spectra and one from the formula. ``conflict`` means
that the formula cannot be right for a pure sample; an impurity gives the same picture, so a
conflict asks for a look and never changes a formula.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ailsa.analysis.peak_table import PeakTable
from ailsa.lsd.generator import parse_molecular_formula

# share of the usual height of its kind (with or without hydrogen); weaker lines may be an
# impurity
STRONG = 0.45
SNR_SURE = 8.0
GOOD_SPECTRUM = 20.0  # usual signal-to-noise from which missing lines mean something
SPARE_LINES, SPARE_SHARE = 3, 0.1  # so many strong lines more than carbons, and at least this share
MISSING_SHARE = 0.45  # share of carbons without a line, beyond what symmetry usually hides
VALENCE = {
    "C": 4,
    "N": 3,
    "P": 3,
    "Si": 4,
    "B": 3,
    "O": 2,
    "S": 2,
    "Se": 2,
    "H": 1,
    "F": 1,
    "Cl": 1,
    "Br": 1,
    "I": 1,
}


@dataclass
class Finding:
    check: str
    result: str  # conflict | fits | open
    text: str


@dataclass
class FormulaReport:
    formula: str
    verdict: str  # conflict | no conflict found
    findings: list[Finding]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_formula(formula: str, table: PeakTable) -> FormulaReport:
    """Compare a formula with a peak table that was built WITHOUT a carbon count."""
    counts = parse_molecular_formula(formula)
    carbons, hydrogens = counts.get("C", 0), counts.get("H", 0)
    findings: list[Finding] = []

    def usual(bare: bool, top: int) -> float:
        heights = sorted(
            (c.snr for c in table.carbons if c.snr and (not c.protons) == bare), reverse=True
        )[: max(1, top)]
        return float(np.median(heights)) if heights else 0.0

    lines = sum(c.snr > 0 for c in table.carbons)
    height = {False: usual(False, carbons // 2), True: usual(True, carbons // 4)}
    strong = [
        c for c in table.carbons if c.snr >= SNR_SURE and c.snr > STRONG * height[not c.protons]
    ]
    clear = max(height.values()) >= GOOD_SPECTRUM

    said = f"{len(strong)} strong 13C lines, {carbons} carbons in the formula"
    if len(strong) - carbons >= max(SPARE_LINES, SPARE_SHARE * carbons):
        findings.append(
            Finding(
                "carbon count",
                "conflict",
                said + ": more lines than carbons, so the formula is too small "
                "or the sample is a mixture",
            )
        )
    elif clear and carbons - lines > MISSING_SHARE * carbons:
        findings.append(
            Finding(
                "carbon count",
                "conflict",
                f"only {lines} lines in all, {carbons} carbons in the formula: "
                "high symmetry, or the formula is too large",
            )
        )
    elif abs(len(strong) - carbons) <= 1:
        findings.append(Finding("carbon count", "fits", said))
    else:
        findings.append(
            Finding(
                "carbon count",
                "open",
                said + ": equivalent, hidden or impurity lines have to explain the difference",
            )
        )

    least, most = sum(min(c.h_options) for c in strong), sum(max(c.h_options) for c in strong)
    unsaturation = 1 + sum((VALENCE.get(k, 2) - 2) * n for k, n in counts.items()) / 2
    if len(strong) <= carbons and least > hydrogens:
        findings.append(
            Finding(
                "hydrogen count",
                "conflict",
                f"at least {least} H on the carbons seen, {hydrogens} H in the formula",
            )
        )
    elif len(strong) == carbons and "HSQC" in table.experiments:
        rest = hydrogens - most
        room = sum(
            n * {"O": 1, "S": 1, "N": 3, "P": 2, "B": 2, "Si": 3}.get(k, 0)
            for k, n in counts.items()
        )
        findings.append(
            Finding(
                "hydrogen count",
                "conflict" if rest > room else "fits",
                f"{least} to {most} H on carbon, {hydrogens} H in the formula, "
                f"room for {room} H on other atoms",
            )
        )
    else:
        findings.append(
            Finding(
                "hydrogen count",
                "open",
                f"{least} to {most} H on the {len(strong)} carbons seen, "
                f"{hydrogens} H in the formula",
            )
        )

    if unsaturation % 1:
        findings.append(
            Finding(
                "parity",
                "conflict",
                f"{unsaturation:g} rings and double bonds: no neutral molecule with all "
                "electrons paired; an ion, or the formula of an adduct",
            )
        )
    flat = [c for c in strong if c.ppm > 108]
    if len(strong) <= carbons and len(flat) / 2 > unsaturation + 0.5:
        findings.append(
            Finding(
                "unsaturation",
                "conflict",
                f"{len(flat)} lines above 108 ppm need {len(flat) / 2:g} double bonds, "
                f"the formula allows {unsaturation:g}",
            )
        )
    oxygen = counts.get("O", 0)
    if (
        oxygen
        and clear
        and not counts.get("S")
        and not counts.get("N")
        and not counts.get("P")
        and not counts.get("Si")
    ):
        bearing = [c for c in table.carbons if 48 < c.ppm < 105 or c.ppm > 150]
        if not bearing:
            findings.append(
                Finding(
                    "oxygen",
                    "conflict",
                    f"{oxygen} O in the formula, but no carbon at 48-105 or above 150 ppm "
                    "that could carry one",
                )
            )

    verdict = "conflict" if any(f.result == "conflict" for f in findings) else "no conflict found"
    return FormulaReport(formula, verdict, findings)
