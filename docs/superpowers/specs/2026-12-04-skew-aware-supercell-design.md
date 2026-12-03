# Design: skew-aware auto-supercell (v2) — minimum-image validity for FFV, added LCD validity iteration

Date: 2026-12-04
Status: draft for approval
Supersedes: the τ = σ_max + 3.73 trigger of the shipped v1.0.1 auto-supercell
(docs/superpowers/specs/2026-12-03-auto-supercell-design.md §3.1-3.2), whose
mechanics — ASE replication in `prepare_input`, `--no-auto-supercell` flag,
summary line, no atom-count cap — this design reuses unchanged.

## 1. Problem (measured, this session)

v1's trigger checks that a probe's contact range fits under per-axis wrapping:
τ = σ_max + 3.73. That criterion is sufficient for near-orthogonal cells but not
in general:

- **YEFNEC 2024** (a = 9.02 Å, all angles 60°): w = (7.36, 7.36, 7.36) ≥ τ = 7.16
  → v1 does not replicate. GPoreU reports FFV 0.985 while its own 2×2×2 run and
  PBMV's 2×/3× runs agree at 0.694-0.699. (+41 % error, nothing catches it.)
- **Al-2014** (78/102/165°, w_min = 4.96): also corrupted inside probe reach
  (first distance error at 2.49 Å) and must keep firing under v2.
- Meanwhile every cell the current rule leaves alone (PIM1, Cu, MECVUM, Zr,
  Al-333, Cd-333) matches PBMV's same-cell values — the fix must not regress them.

Mechanism: GPoreU's distance fields round each fractional displacement component
into ±0.5 (minimum image). That equals the true distance only while the shortest
displacement lies inside the rounding parallelepiped — guaranteed **only below
w_i/2 per axis**. A dedicated fidelity probe (random displacement vectors,
rounding vs true nearest image, all seven samples in scope) confirms the first
error sits at w_min/2 in every cell, angles included: the guarantee is sharp
(YEFNEC example: Δf = (0.4,0.4,0.4) → reported 8.84 Å, truth 5.42 Å). FV_PO
consumes point-to-framework distances out to r_N2 + σ_max ≈ 4 Å everywhere, so
in a cell with w_min ≲ 2(r_N2+σ_max) the FFV is inflated. LCD consumes distances out to
LCD/2 — material-dependent, no fixed rule can cover it a priori (YEFNEC 12.19 vs
true 6.8; Zr 37.63 vs 33.36; both inflate even where τ passes).

## 2. Rule v2

Let σ = max framework vdW radius, r_N2 the nitrogen probe radius, w_i the
perpendicular widths (as v1), LCD the computed largest-cavity diameter.

### 2a. Pre-compute rule (replaces τ; same place, `prepare_input`)

Replicate until, for every axis i:

    w_i >= T,        T = kappa * (r_N2 + sigma),        kappa = 2.4

n_i = ceil(T / w_i) as in v1 (minimum multipliers, smallest passing cell).
T subsumes v1's contact requirement whenever kappa*r_N2 > 3.73 (true at
kappa = 2.4). Kappa = 2.4 carries the derivation's factor-2 (exactness radius is
w/2, requirement is the full consumption range) plus 20 % margin; measured
broken cells sit at ratio w/(r_N2+σ) ≤ 2.0, measured clean cells at ≥ 2.8.

### 2b. LCD validity iteration (new, in the CLI driver after the first pass)

If the LCD method ran: while **LCD > mu * w_min** (mu = 1.1 — the computed
cavity diameter must fit inside the cell's own exactness guarantee, using
requirement w_i >= LCD/2 for every axis i, i.e. w_min >= LCD, + 10 %), multiply
every deficient axis by ceil(LCD / w_i) — per-axis minimum again — and rerun the
whole pipeline on the new cell. Stop on success, on oscillation (LCD_new >=
LCD_old after a round: report last value + warning), or after 3 rounds.
A hard cap on total cells (current replication product ≤ 64) emits a warning
instead of replicating further. Quantities from the FFV rule and the LCD
iterations are all reported at the final (largest) cell — one structure, one
cell, all properties.

## 3. Backtest expectations (measured cells, verified by MI-fidelity probing)

Measured with a per-cell minimum-image fidelity test (random displacement
vectors, rounding-into-+-0.5 vs true nearest image): the first distance error
sits at w_min/2 in every cell, angle included — the guarantee is sharp, and
FFV is corrupted iff w_min/2 < R = r_N2 + sigma. Widths below are perpendicular
widths, measured directly from each cif.

| sample | angles | measured w_min | probe reach R | corrupt region inside reach? | 2a action (T = 2.4R) | expected final |
|---|---|---|---|---|---|---|
| YEFNEC | 60° | 7.36 | 3.72 | yes (err from 3.68) | (2,2,2), w->18.04 | FFV 0.694±0.01 = PBMV 2×/3× ✓ |
| Al-2014 | 78/102/165° | 4.96 | 3.94 | yes (2.49) | (2,2,2), w->9.92 — the cell where 0.088 was validated | FFV 0.088 |
| KEGZOL/F | 60° | 6.70 | 3.81 | yes (3.36, 7.6 % of reach volume) | replicate per axis, w->13.4 | FFV within PBMV-same-cell noise (v1 validated (2,2,1)-era value 0.657; revalidate at v2's exact multipliers) |
| PIM1 | 90° (43.9^3 box!) | 43.86 | 3.94 | **no** (needs >87.7 cell to err) | none | FFV 0.5233 unchanged |
| Cu | 120/120/90° | 22.22 | 4.17 | no (11.11) | none | unchanged 0.7483 |
| MECVUM | 109.5° | 11.98 | 3.88 | no (5.99) | none | unchanged 0.595 |
| Zr | 60° | 32.08 | 3.94 | no (16.08) | none (1x1 FFV drift to supercell is FV_PO surface-definition physics, shared with PBMV — documented, not a validity bug) | PLD 29.54; LCD via 2b below |
| Al-333/Cd-333 | — | ≥ 18.8 | ≤ 3.7 | no | none | unchanged |

Kappa calibration from this table alone: broken cells reach ratio w/R ≤ 2.0,
healthy ≥ 3.1 — any kappa in [2.1, 2.9] classifies the whole set identically;
2.4 is chosen as the gap centre, with the derivation anchor (a bare factor 2:
exactness radius w/2 must exceed the consumption range R) plus 20 % margin.

## 4. Interfaces, config, CLI, summary

- Threshold constants in `structure.py` next to v1's helper; `auto_supercell`
  flag, `--no-auto-supercell`, summary line format: unchanged; a second line
  `lcd-supercell : AxBxC` appears when rule 2b fired; rule 2a reworded to record
  T and the driving axis.
- `DEFAULT_CONFIG`: `auto_supercell` unchanged; new keys `kappa_mi` (2.4) and
  `lcd_margin` (1.1) exposed for tests and honesty, defaults as above.
- Iteration round cap = 3 and cell cap = 64 are internal constants with warnings.

## 5. Non-goals

- No touching PBMV or the winding/PLD criterion (settled separately).
- No GPU-side distance kernel change: minimum-image remains by design; this fix
  picks a cell where minimum image is exact.
- No per-method cell divergence (one cell reports all properties, per §2b).
