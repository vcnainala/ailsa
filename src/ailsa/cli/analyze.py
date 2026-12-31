"""CLI commands for analysis tools."""

import json
import os
import re
from pathlib import Path

import click

from ailsa.processing import AdaptivePeakPicker
from ailsa.readers import BrukerReader


@click.group()
def analyze() -> None:
    """Analysis tools for structure elucidation."""
    pass


@analyze.command("symmetry")
@click.argument("formula")
@click.argument("c13_path", type=click.Path(exists=True))
@click.option(
    "--threshold",
    "-t",
    type=float,
    default=None,
    help="Peak threshold (auto if not set).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format.",
)
def analyze_symmetry(
    formula: str, c13_path: str, threshold: float | None, output_format: str
) -> None:
    """Compare observed 13C peaks with expected carbon count from formula.

    FORMULA is the molecular formula (e.g., C13H18O2).
    C13_PATH is the path to the 13C Bruker experiment.

    Returns raw comparison of observed signal count vs expected carbon count.
    The AI agent interprets the difference using symmetry detection knowledge.
    """
    # Read 1D spectrum
    spectrum = BrukerReader.read_1d(c13_path)

    # Pick peaks
    picker = AdaptivePeakPicker()
    if threshold is not None:
        peaks = picker.pick_peaks(spectrum, threshold=threshold)
    else:
        peaks = picker.pick_peaks(spectrum)

    # Parse carbon count from formula
    match = re.search(r'C(\d+)', formula)
    if not match:
        click.echo("Error: Could not parse carbon count from formula", err=True)
        raise SystemExit(1)

    expected_carbons = int(match.group(1))
    observed_peaks = len(peaks.peaks)
    difference = expected_carbons - observed_peaks

    if output_format == "json":
        data = {
            "formula": formula,
            "expected_carbons": expected_carbons,
            "observed_peaks": observed_peaks,
            "difference": difference,
            "overcount_alarm": difference < 0,
            "overcount_excess": max(0, -difference),
        }
        click.echo(json.dumps(data, indent=2))
    else:
        click.echo(f"Symmetry Analysis for {formula}")
        click.echo(f"  Expected carbons: {expected_carbons}")
        click.echo(f"  Observed peaks: {observed_peaks}")
        click.echo(f"  Difference: {difference}")
        if difference > 0:
            click.echo(f"  → {difference} carbons may be equivalent due to symmetry")
        elif difference < 0:
            click.echo(
                f"  → Warning: more signals than carbons ({observed_peaks} observed vs"
                f" {expected_carbons} expected) — likely noise, not symmetry."
                " Re-pick with --snr-floor 5 or higher before proceeding."
            )


@analyze.command("grouping")
@click.argument("shifts")
@click.option(
    "--multiplicities",
    "-m",
    type=str,
    default=None,
    help="Comma-separated DEPT multiplicities (CH, CH2, CH3, CH/CH3).",
)
@click.option(
    "--tolerance",
    "-t",
    type=float,
    default=0.25,
    help="Distance tolerance in ppm (default: 0.25).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format.",
)
def analyze_grouping(
    shifts: str,
    multiplicities: str | None,
    tolerance: float,
    output_format: str,
) -> None:
    """Group carbon signals by proximity and multiplicity compatibility.

    SHIFTS is a comma-separated list of chemical shifts (e.g., "44.90,45.03,129.38").

    Uses complete linkage clustering with optional DEPT multiplicity filtering.
    Output includes LSD-compatible atom lists for combinatorial exchange commands.
    """
    # Lazy import
    from ailsa.detection.grouping import group_signals

    # Parse shifts
    try:
        shift_list = [float(s.strip()) for s in shifts.split(",")]
    except ValueError as err:
        click.echo("Error: Invalid shift format. Use comma-separated floats.", err=True)
        raise SystemExit(1) from err

    # Parse multiplicities if provided
    mult_list: list[str | None] | None = None
    if multiplicities is not None:
        mult_list = [m.strip() if m.strip() else None for m in multiplicities.split(",")]
        if len(mult_list) != len(shift_list):
            click.echo(
                f"Error: Multiplicity count ({len(mult_list)}) must match "
                f"shift count ({len(shift_list)})",
                err=True,
            )
            raise SystemExit(1)

    # Run grouping
    result = group_signals(shift_list, mult_list, tolerance=tolerance)

    # Output
    if output_format == "json":
        click.echo(result.model_dump_json(indent=2))
    else:
        # Custom text format with LSD atom lists and per-atom details
        click.echo(f"Signal Grouping (tolerance: {tolerance} ppm)")
        click.echo(f"Total signals: {result.total_signals}")
        click.echo(f"Groups found: {len(result.groups)}")
        click.echo(f"Ungrouped: {len(result.ungrouped)}")

        if result.groups:
            click.echo("")
            click.echo("Groups:")
            for i, group in enumerate(result.groups, 1):
                # Show LSD atom list
                click.echo(f"  Group {i}: {group.lsd_atom_list()}")

                # Show per-atom details
                for atom_id, shift, idx in zip(
                    group.atom_ids, group.shifts, group.indices, strict=True
                ):
                    mult_str = ""
                    if group.multiplicities is not None:
                        idx_in_group = group.indices.index(idx)
                        if group.multiplicities[idx_in_group] is not None:
                            mult_str = f" ({group.multiplicities[idx_in_group]})"
                    click.echo(f"    Atom {atom_id}: {shift:.2f} ppm{mult_str}")

                # Show span and centroid
                click.echo(f"    Span: {group.span:.3f} ppm, Centroid: {group.centroid:.2f} ppm")

        if result.ungrouped:
            click.echo("")
            click.echo("Ungrouped (single atoms):")
            for idx in result.ungrouped:
                atom_id = idx + 1  # Convert to 1-based
                shift = shift_list[idx]
                mult_str = ""
                if mult_list is not None and mult_list[idx] is not None:
                    mult_str = f" ({mult_list[idx]})"
                click.echo(f"  Atom {atom_id}: {shift:.2f} ppm{mult_str}")

        if result.warnings:
            click.echo("")
            click.echo("Warnings:")
            for warning in result.warnings:
                click.echo(f"  {warning}")

        # Always show false positive warning
        click.echo("")
        click.echo("Note: Close shifts may represent truly different carbons.")
        click.echo("Verify by checking DEPT multiplicities and HMBC connectivity.")


def _switched_off(name: str, quiet: bool = False) -> bool:
    """True when AILSA_OFF names this step (comma-separated), so that a study can run without it."""
    off = name in {part.strip() for part in os.environ.get("AILSA_OFF", "").split(",")}
    if off and not quiet:
        click.echo(json.dumps({"switched_off": name}))
    return off


@analyze.command("peak-table")
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--formula",
    default=None,
    help="Molecular formula: keeps as many carbons as it has, best supported first.",
)
@click.option(
    "--correlations/--no-correlations",
    default=True,
    help="Also list the scored HMBC peaks (default: yes).",
)
@click.option(
    "--min-score",
    type=float,
    default=0.5,
    help="Leave out HMBC peaks with a lower score (default: 0.5).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format.",
)
def analyze_peak_table(
    folder: str, formula: str | None, correlations: bool, min_score: float, output_format: str
) -> None:
    """Prepare one table of carbons, hydrogens and HMBC peaks from all spectra.

    FOLDER is the compound folder with its Bruker experiments (1/, 2/, ...).

    A draft for checking: rows marked "check" are uncertain, every dropped signal is listed with
    the reason, and the score of an HMBC peak says how likely it is real, not that it is.
    """
    from ailsa.analysis.correlations import read_correlations
    from ailsa.analysis.peak_table import build_peak_table
    from ailsa.lsd.generator import parse_molecular_formula

    if _switched_off("peak-table"):
        return
    carbons = parse_molecular_formula(formula).get("C", 0) if formula else None
    try:
        table = build_peak_table(Path(folder), carbons)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    scored = (
        read_correlations(Path(folder), table)
        if correlations and not _switched_off("hmbc-scores", quiet=True)
        else []
    )
    peaks = [peak for peak in scored if peak.score >= min_score]
    if output_format == "json":
        click.echo(
            json.dumps(
                {**table.as_dict(), "correlations": [peak.as_dict() for peak in peaks]}, indent=1
            )
        )
        return
    click.echo(f"{len(table.carbons)} carbons" + (f", {carbons} in {formula}" if carbons else ""))
    for note in table.notes:
        click.echo(f"Note: {note}")
    click.echo("  id    13C     S/N  H        1H                 evidence")
    for row in table.carbons:
        options = "/".join(map(str, row.h_options))
        shifts = " ".join(f"{p:.2f}" for p in row.protons)
        evidence = "; ".join((["check"] if row.doubtful else []) + row.evidence)
        click.echo(
            f"{row.id:4d} {row.ppm:7.2f} {row.snr:7.0f}  {options:8s} {shifts:18s} {evidence}"
        )
    if table.hmbc_only:
        click.echo("Rows seen only in HMBC (ppm): " + " ".join(map(str, table.hmbc_only)))
    if table.unmatched_hsqc:
        click.echo(
            "HSQC peaks without a carbon (1H/13C): "
            + " ".join(f"{h}/{c}" for h, c in table.unmatched_hsqc)
        )
    left_out = [d for d in table.dropped if not d.reason.startswith("foot")]
    if left_out:
        click.echo("Left out: " + "; ".join(f"{d.ppm:g} ({d.reason})" for d in left_out))
    if peaks:
        click.echo("HMBC peaks, likeliest first (carbon id < id of the carbon with the H, score):")
        for peak in peaks:
            pair = " < ".join("|".join(map(str, ids)) for ids in (peak.carbons, peak.protons))
            click.echo(f"  {pair}  {peak.score:.2f}  ({peak.carbon_ppm:g}/{peak.proton_ppm:g})")


@analyze.command("formula-check")
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option("--formula", required=True, help="Molecular formula to compare with the spectra.")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format.",
)
def analyze_formula_check(folder: str, formula: str, output_format: str) -> None:
    """Compare a formula with the spectra before the first run.

    FOLDER is the compound folder with its Bruker experiments (1/, 2/, ...).

    Reports conflicts; an impure sample gives the same picture as a wrong formula. Never changes
    the formula. The exit code is 0 in both cases.
    """
    from ailsa.analysis.formula_check import check_formula
    from ailsa.analysis.peak_table import build_peak_table

    if _switched_off("formula-check"):
        return
    try:
        report = check_formula(formula, build_peak_table(Path(folder)))
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    if output_format == "json":
        click.echo(json.dumps(report.as_dict(), indent=1))
        return
    click.echo(f"{report.formula}: {report.verdict}")
    for finding in report.findings:
        click.echo(f"  {finding.result:8s} {finding.check}: {finding.text}")
