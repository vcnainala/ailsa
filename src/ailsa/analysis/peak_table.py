"""One table of the carbons, their hydrogens and the HSQC evidence, prepared from the spectra by
fixed code.

The table is a report, not a decision: every signal that was left out is listed with the reason,
every carbon carries the evidence for its hydrogen count, and what the spectra leave open stays
open (``h_options``). The agents check the doubtful rows instead of building the table from raw
peak lists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import find_peaks

from ailsa.models import Spectrum1D, Spectrum2D
from ailsa.readers import BrukerReader
from ailsa.readers.bruker import _detect_experiment_type

Array = np.ndarray[Any, Any]

# Signals of the solvent, 13C and 1H, as (low, high) in ppm; water and CHCl3 included for 1H
SOLVENTS: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {
    "cdcl3": ([(76.5, 77.8)], [(7.22, 7.30)]),
    "dmso": ([(38.7, 40.4)], [(2.46, 2.54), (3.28, 3.38)]),
    "meod": ([(48.1, 49.9)], [(3.28, 3.34), (4.78, 4.95)]),
    "cd3od": ([(48.1, 49.9)], [(3.28, 3.34), (4.78, 4.95)]),
    "acetone": ([(28.9, 30.8), (205.5, 207.2)], [(2.02, 2.08), (2.78, 2.88)]),
    "c6d6": ([(127.5, 128.6)], [(7.13, 7.19)]),
    "cd3cn": ([(0.6, 2.0), (117.8, 118.8)], [(1.91, 1.97)]),
    "cd2cl2": ([(53.2, 54.5)], [(5.29, 5.35)]),
    "diox": ([(66.0, 67.6)], [(3.48, 3.60)]),
    "thf": ([(66.3, 68.4), (24.2, 26.5)], [(3.54, 3.62), (1.68, 1.77)]),
    "tol": (
        [(19.7, 21.2), (124.8, 125.8), (127.4, 129.6), (137.0, 138.2)],
        [(2.04, 2.12), (6.94, 7.12)],
    ),
    "pyr": (
        [(122.9, 124.3), (134.9, 136.4), (149.1, 150.6)],
        [(7.16, 7.24), (7.54, 7.60), (8.70, 8.76)],
    ),
}
SNR_FLOOR = 5.0  # as `ailsa pick`
FOOT = (
    0.25,
    0.04,
)  # ppm, share: a line this close to one more than 25 times as high is its foot or a side band
HSQC_REACH = 0.45  # ppm in 13C after referencing
NEXT_CARBON = 0.12  # ppm; carbons this much further away than the nearest one are as good
DEPT_RESIDUE = 0.12  # share of the usual DEPT to 13C ratio
LANE, ROW = (
    0.15,
    0.12,
)  # share of the strongest HSQC peak at the same 1H or 13C shift; below, it is a ridge
WEAK_SPECTRUM = 40.0  # usual 13C signal-to-noise; below it a carbon may show only in the HSQC
METHYL_MAX_C, METHYL_MAX_H = 30.0, 2.7
METHOXY = (50.0, 63.0), (3.0, 4.2)


@dataclass
class Carbon:
    """One 13C signal. ``h_options`` are the hydrogen counts the spectra allow, the likelier one
    first.
    """

    id: int
    ppm: float
    snr: float
    protons: list[float] = field(default_factory=list)
    h_options: list[int] = field(default_factory=lambda: [0])
    evidence: list[str] = field(default_factory=list)
    doubtful: bool = False


@dataclass
class Dropped:
    ppm: float
    snr: float
    reason: str


@dataclass
class PeakTable:
    carbons: list[Carbon]
    dropped: list[Dropped]
    solvent: str
    experiments: dict[str, str]
    hsqc_edited: bool
    hsqc_offset: float
    unmatched_hsqc: list[tuple[float, float]]
    hmbc_only: list[float]
    notes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_experiments(folder: Path) -> dict[str, Path]:
    """The experiments of a compound folder by kind: 13C, 1H, DEPT135, DEPT90, HSQC, HMBC, COSY.
    The first of a kind counts.
    """
    found: dict[str, Path] = {}
    for acqus in sorted(folder.glob("*/acqus"), key=lambda p: (len(p.parent.name), p.parent.name)):
        text = acqus.read_text(encoding="latin1")
        values = {
            k: v.strip().strip("<>")
            for k, _, v in (
                line[3:].partition("=") for line in text.splitlines() if line.startswith("##$")
            )
        }
        pulse, nucleus, flat = (
            values.get("PULPROG", "").lower(),
            values.get("NUC1", ""),
            not (acqus.parent / "acqu2s").exists(),
        )
        if flat:
            kind = (
                ("DEPT135" if "135" in pulse else "DEPT90" if "90" in pulse else "")
                if "dept" in pulse and "deptq" not in pulse
                else ("APT" if any(s in pulse for s in ("jmod", "apt", "deptq")) else nucleus)
            )
        else:
            second = (acqus.parent / "acqu2s").read_text(encoding="latin1")
            try:
                kind = _detect_experiment_type(pulse, "", "")
            except ValueError:
                continue
            if kind in ("HSQC", "HMBC") and "##$NUC1= <15N>" in second:
                continue
        if kind in ("13C", "1H", "DEPT135", "DEPT90", "APT", "HSQC", "HMBC", "COSY"):
            found.setdefault(kind, acqus.parent)
    return found


def noise_of(values: Array) -> float:
    spread = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    return (
        spread
        if np.isfinite(spread) and spread > 0
        else float(np.max(np.abs(values)) or 1.0) * 1e-3
    )


def solvent_of(name: str | None) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    plain = "".join(ch for ch in (name or "").lower() if ch.isalnum())
    return next((v for k, v in SOLVENTS.items() if k in plain), ([], []))


def lines_1d(
    spectrum: Spectrum1D, negative: bool = False, floor: float = SNR_FLOOR
) -> list[tuple[float, float]]:
    """(ppm, signed SNR) of every line above the noise, strongest first."""
    data, ppm = np.asarray(spectrum.data, float), np.asarray(spectrum.ppm_scale, float)
    data = data - np.median(data)
    noise, step = noise_of(data), abs(float(ppm[1] - ppm[0]))
    result: list[tuple[float, float]] = []
    for sign in (1, -1) if negative else (1,):
        at, _ = find_peaks(
            sign * data,
            height=floor * noise,
            prominence=0.6 * floor * noise,
            distance=max(1, int(0.03 / step)),
        )
        result += [(float(ppm[k]), float(data[k] / noise)) for k in at]
    return sorted(result, key=lambda line: -abs(line[1]))


def matrix(spectrum: Spectrum2D) -> tuple[Array, Array, Array]:
    """Data with 13C (or the second 1H) in rows, and both scales."""
    rows, columns = (
        np.asarray(spectrum.f1_ppm_scale, float),
        np.asarray(spectrum.f2_ppm_scale, float),
    )
    data = np.asarray(spectrum.data, float)
    return (data if data.shape == (len(rows), len(columns)) else data.T), rows, columns


def apexes(
    data: Array, rows: Array, columns: Array, reach: tuple[float, float], floor: float
) -> tuple[Array, Array]:
    """Rows and columns of the local maxima of |data| above ``floor``."""
    size = tuple(
        2 * max(1, int(round(r / abs(float(s[1] - s[0]))))) + 1
        for r, s in zip(reach, (rows, columns), strict=True)
    )
    size_up = np.abs(data)
    found: tuple[Array, Array] = np.nonzero(
        (size_up > floor) & (maximum_filter(size_up, size=size) == size_up)
    )
    return found


def best_offset(
    shifts: Array,
    weights: Array,
    lines: Array,
    reach: float = 2.5,
    step: float = 0.05,
    near: float = 0.15,
) -> float:
    """What to add to 2D shifts so that they fall on the 1D lines; 0 unless another value is
    clearly better.
    """
    if not len(shifts) or not len(lines):
        return 0.0
    moves = np.arange(-reach, reach + step / 2, step)
    fit = np.array(
        [
            (
                weights
                * np.exp(-((np.abs(shifts[:, None] + m - lines[None, :]).min(axis=1) / near) ** 2))
            ).sum()
            for m in moves
        ]
    )
    here, best = fit[len(moves) // 2], int(np.argmax(fit))
    return float(round(moves[best], 3)) if fit[best] > 1.1 * here else 0.0


def hsqc_peaks(
    spectrum: Spectrum2D, hydrogen_solvent: list[tuple[float, float]]
) -> list[tuple[float, float, float]]:
    """(1H, 13C, signed height) without the ridges beside strong peaks."""
    data, rows, columns = matrix(spectrum)
    noise = noise_of(data)
    ky, kx = apexes(
        data, rows, columns, (0.4, 0.02), max(8 * noise, 0.01 * float(np.abs(data).max()))
    )
    peaks = [
        (float(columns[x]), float(rows[y]), float(data[y, x])) for y, x in zip(ky, kx, strict=True)
    ]
    kept = []
    for h, c, z in peaks:
        lane = max(abs(b) for a, _, b in peaks if abs(a - h) < 0.03)
        row = max(abs(b) for _, e, b in peaks if abs(e - c) < 0.6)
        if (
            abs(z) >= LANE * lane
            and abs(z) >= ROW * row
            and not any(a <= h <= b and abs(z) < 0.3 * abs(data).max() for a, b in hydrogen_solvent)
        ):
            kept.append((h, c, z))
    return kept


def turned(marks: list[tuple[float, float]], protons: dict[float, list[float]]) -> float:
    """1 if CH and CH3 point up in a spectrum with signs, -1 if it was phased the other way round.

    ``marks`` are (13C shift, signed height), ``protons`` the HSQC protons by carbon shift. A CH
    at 100-160 ppm with an aromatic hydrogen and a high-field methyl must point up, a carbon with
    two different hydrogens must point down.
    """
    total = 0.0
    for ppm, height in marks:
        mine = next((h for p, h in protons.items() if abs(p - ppm) < 0.15), [])
        if (100 < ppm < 160 and (not mine or max(mine) > 6.3)) or (
            90 < ppm < 112 and len(mine) == 1 and 4 < mine[0] < 6.3
        ):
            total += 2 * np.sign(height)
        elif mine and len(mine) == 2 and max(mine) - min(mine) > 0.08 and ppm < 90:
            total -= 0.5 * np.sign(height)
        elif 8 < ppm < 24 and (not mine or max(mine) < 1.4):
            total += np.sign(height)
    return -1.0 if total < 0 else 1.0


def clean_dept(
    dept: list[tuple[float, float]], lines: list[tuple[float, float]], reach: float = 0.15
) -> list[tuple[float, float]]:
    """DEPT lines without the residues of quaternary carbons, which stay small against the same
    line in the 13C spectrum.
    """
    pairs = [
        (p, s, max((q for x, q in lines if abs(x - p) <= reach), default=0.0)) for p, s in dept
    ]
    ratios = sorted(abs(s) / q for _, s, q in pairs if q > 0)
    typical = ratios[int(0.75 * len(ratios))] if ratios else 0.0
    return [(p, s) for p, s, q in pairs if q == 0 or abs(s) > DEPT_RESIDUE * typical * q]


def methines(
    d90: list[tuple[float, float]],
    d135: list[tuple[float, float]],
    lines: list[tuple[float, float]],
) -> tuple[list[float], bool]:
    """Shifts of the CH in a DEPT-90, and whether the spectrum is strong enough to say that a
    missing line is no CH.
    """
    best: dict[float, float] = {}
    for ppm, _ in d135 or lines:
        height = abs(sign_at(d135 or lines, ppm))
        best[ppm] = abs(sign_at(d90, ppm)) / height if height else 0.0
    top = max(best.values(), default=0.0)
    return [p for p, share in best.items() if top > 0 and share > 0.4 * top], top > 0.5


def sign_at(lines: list[tuple[float, float]], ppm: float, reach: float = 0.15) -> float:
    near = [(abs(p - ppm), s) for p, s in lines if abs(p - ppm) <= reach]
    return min(near)[1] if near else 0.0


def build_peak_table(folder: Path, carbons_in_formula: int | None = None) -> PeakTable:
    experiments = find_experiments(folder)
    if "13C" not in experiments and "APT" not in experiments:
        raise ValueError(f"no 13C spectrum in {folder}")
    plain = BrukerReader.read_1d(experiments.get("13C", experiments.get("APT", folder)))
    carbon_solvent, hydrogen_solvent = solvent_of(plain.solvent)
    notes: list[str] = []
    dropped: list[Dropped] = []
    lines = [(p, abs(s)) for p, s in lines_1d(plain, negative="13C" not in experiments)]

    kept: list[tuple[float, float]] = []
    for ppm, snr in lines:
        reason = ""
        if any(a <= ppm <= b for a, b in carbon_solvent):
            reason = "solvent"
        elif any(abs(ppm - p) < FOOT[0] and snr < FOOT[1] * s for p, s in lines):
            reason = "foot of a strong line"
        elif abs(ppm) < 0.12:
            reason = "TMS"
        elif not -5 < ppm < 230:
            reason = "outside the range of organic compounds"
        if reason:
            dropped.append(Dropped(round(ppm, 3), round(snr, 1), reason))
        else:
            kept.append((ppm, snr))

    peaks: list[tuple[float, float, float]] = []
    if "HSQC" not in experiments:
        notes.append("no HSQC found: hydrogens come from DEPT alone")
    offset, edited = 0.0, False
    row_signal = np.zeros(len(kept))
    if "HSQC" in experiments:
        hsqc = BrukerReader.read_2d(experiments["HSQC"])
        raw = hsqc_peaks(hsqc, hydrogen_solvent)
        strongest = max((abs(z) for *_, z in raw), default=1.0)
        both = [sum(abs(z) for *_, z in raw if sign * z > 0.05 * strongest) for sign in (1, -1)]
        edited = min(both) > 0.04 * sum(both)
        shifts = np.array([c for _, c, _ in raw])
        offset = best_offset(
            shifts, np.sqrt(np.abs([z for *_, z in raw])), np.array([p for p, _ in kept])
        )
        peaks = [(h, c + offset, z) for h, c, z in raw]
        if not edited:
            notes.append("HSQC is not edited: it does not tell CH2 from CH and CH3")
        if raw and kept:
            data, rows, columns = matrix(hsqc)
            order = np.argsort(rows)
            inside = np.abs(
                data[
                    :,
                    ~np.any(
                        [(columns > a) & (columns < b) for a, b in hydrogen_solvent]
                        or [columns > 1e9],
                        axis=0,
                    ),
                ]
            )
            row_signal = np.interp(
                [p - offset for p, _ in kept], rows[order], inside.max(axis=1)[order]
            ) / float(np.median([abs(z) for *_, z in raw]))

    support_hmbc = np.zeros(len(kept))
    hmbc_only: list[float] = []
    if "HMBC" in experiments and kept:
        data, rows, _ = matrix(BrukerReader.read_2d(experiments["HMBC"]))
        strength = np.sort(np.abs(data), axis=1)[:, -max(3, data.shape[1] // 100) :].mean(axis=1)
        floor = noise_of(strength) + float(np.median(strength))
        order = np.argsort(rows)
        support_hmbc = (
            np.interp([p - offset for p, _ in kept], rows[order], strength[order]) / floor
        )
        at, _ = find_peaks(strength[order], height=4 * floor, prominence=2 * floor)
        seen = [p for p, _ in kept] + [(a + b) / 2 for a, b in carbon_solvent]
        hmbc_only = [
            round(float(rows[order][k] + offset), 1)
            for k in at
            if min(abs(rows[order][k] + offset - p) for p in seen) > 1.0
        ]

    dept = {
        k: lines_1d(BrukerReader.read_1d(experiments[k]), negative=True)
        for k in ("DEPT135", "DEPT90", "APT")
        if k in experiments
    }
    dept = {k: v if k == "DEPT90" else clean_dept(v, kept) for k, v in dept.items()}
    ch90, judge90 = (
        methines(dept["DEPT90"], dept.get("DEPT135", []), kept) if "DEPT90" in dept else ([], False)
    )
    used: dict[int, list[tuple[float, float]]] = {}
    unmatched: list[tuple[float, float]] = []
    extra: list[tuple[float, float, float]] = []
    for h, c, z in peaks:
        near = sorted((abs(c - p), k) for k, (p, _) in enumerate(kept))
        if not near or near[0][0] > HSQC_REACH:
            if (
                near
                and near[0][0] <= 0.6
                or not 3 < c < 220
                or any(a - 0.5 < c < b + 0.5 for a, b in carbon_solvent)
            ):
                unmatched.append((round(h, 3), round(c, 2)))
            else:
                extra.append((h, c, z))
            continue
        for away, k in near:
            if away <= near[0][0] + NEXT_CARBON:
                used.setdefault(k, []).append((h, z))

    # HSQC rows without a 13C line: a carbon that the 13C spectrum is too weak to show
    usual_height = float(np.median([abs(z) for *_, z in peaks])) if peaks else 1.0
    usual_line = float(np.median([kept[k][1] for k in used])) if used else 0.0
    groups: list[list[tuple[float, float, float]]] = []
    for peak in sorted(extra, key=lambda p: p[1]):
        if groups and peak[1] - groups[-1][-1][1] < 0.3:
            groups[-1].append(peak)
        else:
            groups.append([peak])
    for group in groups:
        if max(abs(z) for *_, z in group) < 0.15 * usual_height or usual_line > WEAK_SPECTRUM:
            unmatched += [(round(h, 3), round(c, 2)) for h, c, _ in group]
            continue
        used[len(kept)] = [(h, z) for h, _, z in group]
        weights = [abs(z) for *_, z in group]
        kept.append((float(np.average([c for _, c, _ in group], weights=weights)), 0.0))
    missing = len(kept) - len(row_signal)
    row_signal, support_hmbc = np.pad(row_signal, (0, missing)), np.pad(support_hmbc, (0, missing))

    protons = {kept[k][0]: [h for h, _ in mine] for k, mine in used.items()}
    if edited:
        up = turned([(kept[k][0], z) for k, mine in used.items() for _, z in mine], protons)
        used = {k: [(h, z * up) for h, z in mine] for k, mine in used.items()}
    if "DEPT135" in dept:
        up = turned(dept["DEPT135"], protons)
        dept["DEPT135"] = [(p, s * up) for p, s in dept["DEPT135"]]

    rows_out: list[tuple[Carbon, float]] = []
    for k, (ppm, snr) in enumerate(kept):
        mine = used.get(k, [])
        carbon = Carbon(
            0, round(ppm, 3), round(snr, 1), sorted({round(h, 3) for h, _ in mine}, reverse=True)
        )
        d135, apt = (
            sign_at(dept[name], ppm) if name in dept else 0.0 for name in ("DEPT135", "APT")
        )
        d90 = any(abs(p - ppm) < 0.15 for p in ch90)
        total = sum(np.sign(z) * abs(z) for _, z in mine)
        absent = "DEPT135" in dept and not d135 and snr > 25
        if absent and not (mine and edited):
            carbon.evidence.append("not in DEPT-135")
        elif d135 < 0 or (not d135 and mine and edited and total < 0):
            carbon.h_options = [2]
            carbon.evidence.append(
                "DEPT-135 negative" if d135 < 0 else "edited HSQC: opposite sign"
            )
        elif mine or d135 > 0:
            h = float(np.mean([a for a, _ in mine])) if mine else 0.0
            methyl = (ppm < METHYL_MAX_C and h < METHYL_MAX_H) or (
                METHOXY[0][0] < ppm < METHOXY[0][1]
                and METHOXY[1][0] < h < METHOXY[1][1]
                and len(mine) == 1
            )
            if ppm > 90:
                carbon.h_options = [1, 2] if mine and not edited and not d135 and ppm < 125 else [1]
            elif d90:
                carbon.h_options = [1]
                carbon.evidence.append("DEPT-90 positive")
            else:
                carbon.h_options = [3, 1] if methyl else [1, 3]
                if judge90 and d135:
                    carbon.h_options = [3]
                    carbon.evidence.append("not in DEPT-90")
                elif not edited and not d135:
                    carbon.h_options = (
                        [3, 2, 1] if methyl else [2, 1, 3] if len(carbon.protons) > 1 else [1, 2, 3]
                    )
            carbon.evidence.append(
                "HSQC"
                if mine
                else ("DEPT-135 positive, no HSQC peak" if peaks else "DEPT-135 positive")
            )
        elif row_signal[k] > 0.3 and "DEPT135" not in dept:
            carbon.h_options = [1, 0] if ppm > 90 else [0, 1, 2, 3]
            carbon.evidence.append(
                "HSQC signal in this row, the peak lies nearer to another carbon"
            )
        if apt:
            carbon.evidence.append(f"APT {'up' if apt > 0 else 'down'}")
        if not snr:
            carbon.evidence.append("no 13C line, shift from HSQC")
        if 29.5 < ppm < 29.9 and any(1.2 < h < 1.3 for h in carbon.protons):
            carbon.evidence.append("shift of common grease")
        if support_hmbc[k] > 2:
            carbon.evidence.append("HMBC row")
        close = [p for p, _ in kept if 0 < abs(p - ppm) < 0.1]
        carbon.doubtful = bool(
            not snr
            or (snr < 8 and not mine and support_hmbc[k] <= 2)
            or (len(carbon.h_options) > 1 and not 10 < ppm < 26)
            or (close and mine)
        )
        rows_out.append((carbon, 0.7 * bool(mine) + 0.7 * bool(support_hmbc[k] > 2)))

    if carbons_in_formula is not None and len(rows_out) > carbons_in_formula:
        # a carbon without hydrogen gives a weaker line, so each line is measured against its own
        # kind
        usual = {
            bare: float(
                np.median(
                    sorted(
                        (c.snr for c, _ in rows_out if c.snr and (not c.protons) == bare),
                        reverse=True,
                    )[: max(1, carbons_in_formula // 2)]
                    or [1.0]
                )
            )
            for bare in (True, False)
        }
        rows_out.sort(
            key=lambda row: (
                -(row[1] + float(np.log(max(row[0].snr, 4.0) / usual[not row[0].protons])))
            )
        )
        for carbon, _ in rows_out[carbons_in_formula:]:
            dropped.append(
                Dropped(
                    carbon.ppm,
                    carbon.snr,
                    "beyond the carbon count, least support",
                )
            )
        notes.append(
            f"{len(rows_out)} signals for {carbons_in_formula} carbons: "
            "the ones with least support were left out"
        )
        rows_out = rows_out[:carbons_in_formula]
    table = [carbon for carbon, _ in sorted(rows_out, key=lambda row: -row[0].ppm)]
    for number, carbon in enumerate(table, 1):
        carbon.id = number
    return PeakTable(
        table,
        dropped,
        str(plain.solvent or ""),
        {k: v.name for k, v in experiments.items()},
        edited,
        offset,
        unmatched,
        hmbc_only,
        notes,
    )
