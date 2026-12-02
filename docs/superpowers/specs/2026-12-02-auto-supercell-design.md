# Auto-supercell expansion for narrow cells — design

## Intent and why

Every GPoreU stage measures distances with the minimum-image convention.
When a cell is narrower than roughly one probe-plus-atom contact
diameter, periodic-image artefacts dominate: probe-accessible FFV (and
every other grid quantity) can be inflated 2–3x. Observed on the
`bad_comps` set: `2014[Al][nan]3[ASR]1` FFV 0.294 at 1x1 vs a converged
0.084–0.089 at 2x2x2/3x3x3; `0000[Cd][nan]3[ASR]4` similar in kind.
PoreBlazer documents this limitation and offers a manual `supercell`
command; GPoreU should instead detect the case and fix it
automatically, per axis, so results are faithful out of the box.

## Goals

- Detect per-axis deficient widths and replicate only those axes.
- Replication counts fully deterministic from cell + sigma tables.
- Zero behaviour change for every structure whose widths already pass
  (controls verified: IRMOF1, ZIF8, ZIF8AP, WEI, PIM1, Cu, Zr -> 1x1x1).
- Visible in the report and switchable off (`auto_supercell: false`,
  `--no-auto-supercell`).

## Non-goals

- No PBMV "nearest-atom accessibility rule" compatibility switch
  (explicitly rejected).
- No atom-count guardrail (explicitly rejected — nonsensical inputs will
  fail loudly on their own).
- No change to any downstream stage.

## Approach

Inserted in `prepare_input` immediately after `read_cif` and before any
tensor/grid construction: one hook, every stage (grids, connectivity,
psd/FFV, PLD, network, energies) automatically characterizes the
replicated, minimum-image-valid cell. Alternatives considered: replicating
per-stage (would make methods disagree inside one report — rejected) and
volume/atom-count heuristics (wrong criterion — rejected).

## Decided how

- Width per axis: perpendicular interplanar width
  `w1 = V / |b x c|` (rows of the cell matrix), not side lengths — the
  correct measure of narrow directions in skewed cells.
- Threshold: `tau = max(sigma_atom(structure)) + max(sigma_probe)`,
  probes = He 2.58 / N2 3.314 / CH4 3.73 A, framework sigmas from GPoreU's
  own UFF table (so one source of truth).
- Replication: `n_i = max(1, ceil(tau / w_i))`; cell rows scale
  (`a -> n1 a`, ...), atoms tiled by all integer lattice shifts, stable
  ordering; `data['replicate']` recorded.
- Report line (only when replication fired):
  `auto-supercell : 2x2x1 (min width 4.96 < 7.74 A)`.
- Config: `DEFAULT_CONFIG['auto_supercell'] = True`; CLI
  `--no-auto-supercell`; `settings.example.json` mirrors it.

## Verification

Al bad_comp must land on the converged ~0.09 regime with the auto count
(2,2,1); every control structure byte-identical to current outputs;
pure-logic unit tests (widths, counts, tiling) run without CUDA.
