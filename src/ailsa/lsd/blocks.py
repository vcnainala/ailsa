"""Known parts of a molecule as fixed bonds in a second LSD file.

A ring or chain whose atoms and order the spectra already show costs LSD much of its search when
it has to be found again from the correlations. The agents name the atoms; this module writes the
bonds into a copy. The original file stays as it is and has to be searched as well, so that a
wrong block cannot hide the right structure.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

VALENCE = {
    "C": 4,
    "N": 3,
    "O": 2,
    "S": 2,
    "SI": 4,
    "P": 3,
    "B": 3,
    "SE": 2,
}  # S and P may take more: not checked
_CHECKED = {"C", "N", "O", "SI", "B", "SE"}


class BlockError(ValueError):
    """The block does not fit the file."""


@dataclass
class BlockResult:
    text: str
    added: list[tuple[int, int]] = field(default_factory=list)
    already: list[tuple[int, int]] = field(default_factory=list)


def _pairs(atoms: list[int], ring: bool) -> list[tuple[int, int]]:
    if len(set(atoms)) != len(atoms):
        raise BlockError(f"an atom is named twice: {atoms}")
    if len(atoms) < (3 if ring else 2):
        raise BlockError(f"too few atoms for a {'ring' if ring else 'chain'}: {atoms}")
    follow = atoms[1:] + atoms[:1] if ring else atoms[1:]
    return [(min(a, b), max(a, b)) for a, b in zip(atoms, follow, strict=False)]


def add_blocks(text: str, rings: list[list[int]], chains: list[list[int]]) -> BlockResult:
    """Copy of an LSD file with the bonds of the blocks. Raises BlockError when a bond cannot
    exist.
    """
    atoms: dict[int, tuple[str, int, int]] = {}
    fixed: set[tuple[int, int]] = set()
    for line in text.splitlines():
        words = line.split(";")[0].split()
        if len(words) >= 5 and words[0] == "MULT" and words[1].isdigit():
            nitrogen_plus = len(words) > 5 and words[5].lstrip("+-").isdigit() and int(words[5]) > 0
            atoms[int(words[1])] = (
                words[2].upper().rstrip("0123456789"),
                int(words[4]),
                int(nitrogen_plus),
            )
        elif (
            len(words) >= 3
            and words[0] in ("BOND", "COSY")
            and words[1].isdigit()
            and words[2].isdigit()
            and (words[0] == "BOND" or len(words) == 3)
        ):
            a, b = int(words[1]), int(words[2])
            fixed.add((min(a, b), max(a, b)))
    if not atoms:
        raise BlockError("no MULT line in the file")

    result = BlockResult("")
    for pair in [p for r in rings for p in _pairs(r, True)] + [
        p for c in chains for p in _pairs(c, False)
    ]:
        missing = [a for a in pair if a not in atoms]
        if missing:
            raise BlockError(f"atom {missing[0]} has no MULT line")
        if pair in fixed:
            result.already.append(pair)
        elif pair not in result.added:
            result.added.append(pair)
    degree: dict[int, int] = {}
    for a, b in fixed | set(result.added):
        degree[a], degree[b] = degree.get(a, 0) + 1, degree.get(b, 0) + 1
    for a, count in degree.items():
        element, hydrogens, charge = atoms.get(a, ("?", 0, 0))
        if element in _CHECKED and count + hydrogens > VALENCE[element] + charge:
            raise BlockError(
                f"atom {a} ({element}) would have {count} fixed bonds and {hydrogens} H"
            )

    lines = text.splitlines()
    if result.added:
        block = ["; known parts as fixed bonds: search the file without them as well"]
        block += [f"BOND {a} {b}" for a, b in result.added]
        # after the last atom, bond or correlation line, before the filter block and EXIT
        body = [
            i
            for i, line in enumerate(lines)
            if line.split(";")[0].split()[:1]
            and line.split()[0] in ("MULT", "HSQC", "HMQC", "HMBC", "COSY", "BOND")
        ]
        at = max(body) + 1
        lines = lines[:at] + block + lines[at:]
    result.text = "\n".join(lines) + "\n"

    def longer(match: re.Match[str]) -> str:
        known = json.loads(re.sub(r"\n\s*;", " ", match.group(2)))
        return match.group(1) + json.dumps(known + [f"{a} {b}" for a, b in result.added])

    result.text = re.sub(r'("bond_constraints"\s*:\s*)(\[[^\]]*\])', longer, result.text, count=1)
    return result
