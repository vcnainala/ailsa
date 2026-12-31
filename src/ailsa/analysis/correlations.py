"""HMBC peaks read against the peak table, each with a score: how likely is it a real 2- or 3-bond
correlation?

The score comes from a small tree model trained on measured spectra of compounds with known
structures (see ``docs/PEAK-TABLE.md``). It is a hint for the order of the work, never a
constraint: the agents decide which peaks become HMBC commands. A peak whose hydrogen or carbon is
not clear names every candidate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ailsa.analysis.peak_table import PeakTable, apexes, matrix, noise_of
from ailsa.readers import BrukerReader

CARBON_REACH, PROTON_REACH = 0.3, 0.02  # ppm
FEATURES = [
    "snr",
    "above_lane",
    "of_lane_top",
    "of_row_top",
    "off_carbon",
    "off_proton",
    "carbons",
    "protons",
    "carbon_ppm",
    "proton_carbon_ppm",
    "carbon_h",
    "proton_h",
    "hz_to_own",
    "hz_to_satellite",
    "of_strongest",
    "row_step",
    "in_row",
    "in_lane",
    "width",
    "next_proton",
    "next_carbon",
    "split",
]
MODEL = Path(__file__).with_name("correlation_model.json")


@dataclass
class Correlation:
    carbons: list[int]  # ids in the peak table; more than one when they cannot be told apart
    protons: list[int]  # ids of the carbons that carry the hydrogen
    carbon_ppm: float
    proton_ppm: float
    snr: float
    score: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def proton_frequency(experiment: Path) -> float:
    for line in (experiment / "acqus").read_text(encoding="latin1").splitlines():
        if line.startswith("##$SFO1="):
            return float(line.split("=")[1])
    return 500.0


def candidates(folder: Path, table: PeakTable) -> list[tuple[Correlation, list[float]]]:
    """Every HMBC peak that falls on a carbon and a hydrogen of the table, with the features of
    the model.
    """
    if "HMBC" not in table.experiments or not table.carbons:
        return []
    spectrum = BrukerReader.read_2d(folder / table.experiments["HMBC"])
    data, rows, columns = matrix(spectrum)
    data = np.abs(data)
    mhz = proton_frequency(folder / table.experiments["HMBC"])
    noise = noise_of(data)
    carbon = {c.id: c for c in table.carbons}
    shifts = [(c.id, c.ppm) for c in table.carbons]
    own = [(c.id, p) for c in table.carbons for p in sorted(set(c.protons))]
    if not own:
        return []

    # referencing of the carbon axis: the shift that puts most signal on the carbon rows
    order = np.argsort(rows)
    strength = np.sort(data, axis=1)[:, -30:].mean(axis=1)[order]
    moves = np.arange(-1.5, 1.51, 0.05)
    fit = [
        np.log(np.interp([p + m for _, p in shifts], rows[order], strength) + 1e-9).sum()
        - abs(m) * 0.3
        for m in moves
    ]
    move = float(moves[int(np.argmax(fit))])

    lane = np.median(data, axis=0)
    lane_noise = 1.4826 * np.median(np.abs(data - lane), axis=0) + 1e-9
    ky, kx = apexes(data, rows, columns, (0.25, 0.012), max(5 * noise, 0.003 * float(data.max())))
    good = data[ky, kx] > lane[kx] + 5 * lane_noise[kx]
    ky, kx = ky[good], kx[good]
    if len(ky) > 6000:
        top = np.argsort(-data[ky, kx])[:6000]
        ky, kx = ky[top], kx[top]
    if not len(ky):
        return []
    strongest = float(np.median(np.sort(data[ky, kx])[-50:]))
    at_c, at_h = rows[ky] - move, columns[kx]
    row_step, column_step = abs(float(rows[1] - rows[0])), abs(float(columns[1] - columns[0]))
    side = 3 * max(1, int(round(0.012 / column_step)))
    own_c, own_h = np.array([carbon[i].ppm for i, _ in own]), np.array([p for _, p in own])

    best: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[Correlation, list[float]]] = {}
    for a, b, c, h in zip(ky, kx, at_c, at_h, strict=True):
        near_c = sorted((abs(float(c) - p), i) for i, p in shifts)
        near_h = sorted((abs(float(h) - p), i) for i, p in own)
        if near_c[0][0] > CARBON_REACH or near_h[0][0] > PROTON_REACH:
            continue
        group_c = tuple(sorted(i for t, i in near_c if t <= max(near_c[0][0] + 0.12, 0.2)))
        group_h = tuple(sorted({i for t, i in near_h if t <= max(near_h[0][0] + 0.008, 0.012)}))
        height = float(data[a, b])
        hz = np.abs(own_h - h)[np.abs(own_c - c) <= 0.35] * mhz
        first_c, first_h = carbon[group_c[0]], carbon[group_h[0]]
        features = [
            np.log10(height / noise),
            np.log10((height - lane[b]) / lane_noise[b]),
            np.log10(height / data[:, b].max()),
            np.log10(height / data[a].max()),
            near_c[0][0],
            near_h[0][0],
            len(group_c),
            len(group_h),
            float(c),
            first_h.ppm,
            first_c.h_options[0],
            first_h.h_options[0],
            min(float(hz.min()), 300.0) if len(hz) else 300.0,
            min(float(min(np.abs(hz - j).min() for j in (62, 72, 82))), 100.0)
            if len(hz)
            else 100.0,
            np.log10(height / strongest),
            row_step,
            int((np.abs(at_c - c) < 0.25).sum()),
            int((np.abs(at_h - h) < 0.012).sum()),
            float((data[a, max(0, b - side) : b + side + 1] > height / 2).sum()) * column_step,
            min([t for t, i in near_h if i not in group_h] + [0.3]),
            min([t for t, i in near_c if i not in group_c] + [3.0]),
            sum(len({round(p, 2) for p in carbon[i].protons}) for i in group_h),
        ]
        key = group_c, group_h
        if key not in best or height / noise > best[key][0].snr:
            best[key] = (
                Correlation(
                    list(group_c),
                    list(group_h),
                    round(float(c), 2),
                    round(float(h), 3),
                    round(height / noise, 1),
                    0.0,
                ),
                [float(f) for f in features],
            )
    return list(best.values())


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    model: dict[str, Any] = json.loads(MODEL.read_text())
    if model["features"] != FEATURES:
        raise ValueError("the correlation model was trained for other features")
    return model


def score(features: list[float]) -> float:
    """Probability from the trees. A node is [feature, limit, left, right]; a leaf is a number."""
    model, total = load_model(), 0.0
    for node in model["trees"]:
        while isinstance(node, list):
            node = node[2] if features[node[0]] <= node[1] else node[3]
        total += node
    return float(1 / (1 + np.exp(-total)))


def read_correlations(folder: Path, table: PeakTable) -> list[Correlation]:
    """The HMBC peaks of the compound, the likeliest first. The one-bond peak of a carbon to its
    own hydrogen is left out.
    """
    found = []
    for peak, features in candidates(folder, table):
        if set(peak.carbons) & set(peak.protons) and len(peak.carbons) == 1:
            continue
        peak.score = round(score(features), 3)
        found.append(peak)
    return sorted(found, key=lambda peak: -peak.score)
