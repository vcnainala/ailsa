# Formula check, draft peak table, scored HMBC peaks and known parts

Four steps for large molecules, where LSD searches timed out. All were measured with fixed code and LSD 3.5.3
alone. **Four agent runs have
used them so far, and they show no clear gain** (last section), so nothing here says that AILSA solves more compounds with them.

| Step | Command | Switch it off |
|---|---|---|
| Does the formula fit the spectra? | `ailsa analyze formula-check` | `AILSA_OFF=formula-check` |
| Draft table of carbons and hydrogens | `ailsa analyze peak-table` | `AILSA_OFF=peak-table` |
| Score of each HMBC peak | part of `peak-table` | `AILSA_OFF=hmbc-scores` |
| Known rings and chains as fixed bonds | `ailsa lsd blocks` | `AILSA_OFF=blocks` |

Names can be combined with commas. A command that is switched off says so and ends with exit code 0.

## Test data

106 blind AILSA runs on compounds of 9 to 90 heavy atoms. "Solved cases" are the 75 whose proposal agrees with the
published constitution and whose record links the structure to LSD's atom numbers. They are a favourable selection:
their agents' lists are known to have worked. The unsolved large compounds are not among them.

## Formula check

It counts strong 13C lines, hydrogens on carbon, double bonds and carbons that could carry oxygen, and says
`conflict` when the formula cannot explain them.

| | warned |
|---|---|
| 21 formulas known to be wrong | 9 |
| 94 formulas known to be right | 5 (one is an ion, the others gave far more lines than carbons, as impure samples do) |

The limits were chosen on these same formulas, so expect somewhat worse on new ones. It cannot see a formula that is
wrong by two hydrogens or by a heteroatom. A clean report is therefore no proof.

## Draft peak table

Compared with the agents' final atom lists of the 75 solved cases (1,993 carbons), about half a second per compound:

| | share |
|---|---|
| carbon has a line in the table | 94 % |
| right hydrogen count is the first option | 89 % |
| right hydrogen count is among the options | 93 % |
| lines in the table without a carbon | 8 % |

Most of the missing carbons have no hydrogen and give a weak line. Signals left out are listed with the reason.

## Scored HMBC peaks

A small tree model (150 trees, evaluated without an extra dependency) reads 22 features of each peak. It was trained on
1,597 peaks of 120 small compounds from a collection of measured spectra under CC0, and tested on the 75 solved cases, which it
had not seen. Counted are peaks with one possible hydrogen position:

| score above | peaks per compound | real 2- or 3-bond correlation |
|---|---|---|
| 0.95 | 13 | 95 % |
| 0.90 | 19 | 94 % |
| 0.80 | 28 | 90 % |
| 0.50 | 35 | 84 % |

**A score is no substitute for the agents' choice.** One wrong line excludes the right structure, and the searches
show it. The searches in this section and the next used earlier versions of the scores, with similar accuracy:

| HMBC lines given to LSD | right structure among the solutions |
|---|---|
| the agents' own list | 70 of 75 |
| a list chosen by score alone | 12 of 75 |
| 0.4 agents' lines per heavy atom | 18 of 75 |
| the same, plus peaks scored above 0.95 | 22 of 75 |

Adding the peaks above 0.95 to the agents' complete list did harm: 47 instead of 60 of the first 64 cases, then the
test was stopped. Adding scored peaks to the last file of eleven compounds that AILSA had not solved settled none of
them: the search still ran out of time in most, and had no solution in others.

## How many lines a search needs

A random part of the agents' lines of solved cases, 8 s per search. Shown is how many searches finished:

| lines per heavy atom | 25 to 39 heavy atoms | 40 and more |
|---|---|---|
| 0.4 | 6 of 26 | 3 of 16 |
| 0.6 | 11 of 26 | 3 of 13 |
| 0.8 | 13 of 25 | 2 of 11 |
| 1.0 | 14 of 20 | 3 of 11 |
| 1.2 | 13 of 17 | 7 of 10 |
| 1.4 | 11 of 11 | 4 of 5 |

The rows are not from the same compounds, because not every list is long enough for the later rows.

## Known parts as fixed bonds

55 of the solved cases contain a benzene ring or a sugar ring. With only 0.4 HMBC lines per heavy atom, 8 s per search:

| heavy atoms | without blocks | with the rings fixed |
|---|---|---|
| up to 24 | 2 of 16 | 15 of 16 |
| 25 to 39 | 4 of 23 | 17 of 23 |
| 40 and more | 5 of 16 | 9 of 16 |
| all | 11 of 55 | 41 of 55 |

This is an upper limit: the rings were placed from the known structure. In a run the agents have to recognise a ring and
the order of its atoms from the spectra, and a wrong block excludes the right structure. That is why the file without
blocks is always searched too. The fragment goodlist (`DEFF`) does not give this speed, because LSD applies it to
finished structures.

## Open

- Agent runs with and without each step, on compounds of 25 heavy atoms and more.
- `ailsa-lite` does not use these steps yet.

## Agent runs so far

Four blind runs with skill 0.4.0, each compound compared with its first run with skill 0.3.6 (claude-opus-5-6):

| heavy atoms | first run | with the new steps |
|---|---|---|
| 50 | no structure | no structure; a model safety filter stopped the run before the first search |
| 52 | no structure | no structure; 3 searches, 2 timed out, 1 at the cap of 20,000 |
| 32 | right, low confidence, 31 min, $13.30 | right, low confidence, 30 min, $14.01 |
| 32 | right, low confidence, 32 min, $9.70 | right, low confidence, 25 min, $10.95 |

"Right" means the published constitution. The first runs shared the computer with a second run, so the times are not
strictly comparable. Known parts as fixed bonds were used in one run, after two searches at the cap: with two rings and
three heteroatom positions fixed the search ended with 515 structures, with the rings alone with 4,726. Skill 0.4.1
moves that decision before the first search; this has not been measured.
