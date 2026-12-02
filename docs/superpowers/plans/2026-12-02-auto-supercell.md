# Auto-supercell expansion Implementation Plan

**For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GPoreU automatically replicates the unit cell along any axis whose perpendicular width is below `tau = max(sigma_atom) + max(sigma_probe)`, deterministically and per-axis, before any grid/stage work, so minimum-image artefacts cannot corrupt FFV and other properties.

**Architecture:** One hook in `prepare_input` right after `read_cif()` — tile atoms + cell, then everything downstream (tensors, grid, all stages) runs on the replicated structure unchanged. Pure-numpy logic functions are separate from `prepare_input` so they unit-test without CUDA.

**Tech Stack:** Python, numpy, torch/CUDA (integration tests only), pytest, Triton (untouched).

**Spec:** `docs/superpowers/specs/2026-12-02-auto-supercell-design.md`

## Global Constraints

- Only files inside the GPoreU repo (`src/gporeu/`, `tests/`, settings example) change; no new dependencies.
- Cell matrices are row-vector convention: rows of `cell` are `a, b, c`; `coord` is cartesian.
- Replication counts are `n_i = max(1, ceil(tau / w_i))`, fully deterministic — no randomness.
- Probe sigmas for `tau` are the hardcoded defaults already in `prepare_input`: 2.58 (He), 3.314 (N2), 3.73 (CH4) → `max_probe_sigma = 3.73` default parameter.
- No atom-count guardrail (rejected in spec).
- Default behaviour must be bit-identical whenever widths pass (`replicate == (1, 1, 1)` skips all tiling).
- Run tests from the repo root as `PYTHONPATH=src python -m pytest tests/test_supercell.py -v`; GPU integration tests additionally need `GPOREU_TEST_CIF_DIR=/localscratch/danstine/home/workspace/for_fatima/dev/cif_files`.

## Review Focus

- Skewed (triclinic) cells: widths must come from cross products (`V/|b×c|`), never side lengths — a 165°-gamma cell with long sides but 4.9 Å widths is exactly the motivating case.
- Replicate=(1,1,1) fast path: no tiling, no float round-trip, outputs identical to today.
- Disabled switch (`auto_supercell=False` / `--no-auto-supercell`): narrow cells run exactly as the old code.
- Summary report: the `auto-supercell` line appears only when replication fired — parsers of existing `*.summary` files see no change otherwise.
- Tiling order determinism: same input file ⇒ same atom order and same numbers on every run.

---

### Task 1: Pure-numpy supercell logic

**Files:**
- Modify: `src/gporeu/utils/structure.py` (add three functions before `prepare_input`)
- Create: `tests/test_supercell.py`

**Interfaces:**
- Consumes: nothing outside the module (numpy already imported).
- Produces:
  - `cell_widths(cell) -> np.ndarray` — float64 (3,) perpendicular widths; `cell` array-like (3,3) rows.
  - `auto_supercell_counts(cell, atom_sigma_max, max_probe_sigma=3.73) -> ((int, int, int), float, np.ndarray)` — `(replicate, tau, widths)`.
  - `replicate_structure(coord, numbers, types, charges, cell, replicate) -> (coord, numbers, types, charges, cell)` — cartesian tiling over `itertools.product(range(n1), range(n2), range(n3))` in that order with shift `i*a + j*b + k*c`; returns cell with rows scaled row-wise by `n_i`; numpy float64 coord, tiled numbers/charges, tiled `types` list (must stay index-aligned with `coord`).

- [ ] **Step 1: Write the failing tests** in `tests/test_supercell.py` (module-level: no torch import; `import numpy as np`; `from gporeu.utils.structure import cell_widths, auto_supercell_counts, replicate_structure`):
  - `test_cell_widths_orthogonal`: `diag(25., 10., 5.)` → `array([25., 10., 5.])` (allclose).
  - `test_cell_widths_skewed`: rows `a=(10,0,0)`, `b=(5, 5*sqrt(3), 0)`, `c=(0,0,5)` → widths allclose `[8.660254*?, ...]` computed from formulas `V/|b×c|`, `V/|c×a|`, `V/|a×b|` inside the test (w3 = 5.0; assert against the formulas, not hardcoded w1/w2).
  - `test_counts_al_like`: `diag(13., 4.96, 8.18)`, `atom_sigma_max=4.008` → `replicate == (1, 2, 1)`, `tau == pytest.approx(7.738)`.
  - `test_counts_tiny_cube`: `diag(2.5, 2.5, 2.5)`, `atom_sigma_max=3.431` → `(3, 3, 3)`.
  - `test_counts_large_isotropic`: `diag(43.8569,)*3`, `4.008` → `(1, 1, 1)`.
  - `test_counts_exact_tau_boundary`: width exactly `tau` (e.g. `diag(8., 8., 8.)`, `atom_sigma_max=4.27`, `max_probe_sigma=3.73`) → `(1, 1, 1)` (width >= tau passes).
  - `test_counts_deterministic`: two calls on the same inputs return equal tuples.
  - `test_replicate_structure_tiling`: 2-atom structure, `replicate=(2,1,1)` → 4 coord rows; set of first two rows equals original coords (as sets via `np.isclose`); rows 2-3 equal originals + `a`; `cell[0] == 2*a`; `numbers` and `charges` index-aligned (e.g. numbers `[13, 8]` → `[13, 8, 13, 8]`).
  - `test_replicate_structure_identity`: `replicate=(1,1,1)` → inputs unchanged (allclose / equal).
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/test_supercell.py -v` — expect ImportError for the three functions.
- [ ] **Step 3: Implement** the three functions in `structure.py` above `prepare_input`. `cell_widths` and `auto_supercell_counts` as named above; `replicate_structure` per the Interfaces block (docstrings in the file's existing voice). No CUDA, no new imports beyond stdlib `itertools`.
- [ ] **Step 4: Run** the same command — expect all PASS.
- [ ] **Step 5: Commit** `git add src/gporeu/utils/structure.py tests/test_supercell.py && git commit -m "supercell: deterministic per-axis width test and structure tiling helpers"`

### Task 2: prepare_input / run_one integration

**Files:**
- Modify: `src/gporeu/utils/structure.py` (`prepare_input`; move UFF instantiation above the grid build)
- Modify: `src/gporeu/cli.py:329` (`run_one`'s `prepare_input` call)
- Test: append GPU-guarded test to `tests/test_supercell.py` (skip pattern copied from `tests/test_end_to_end.py:22-27`)

**Interfaces:**
- Consumes: Task 1's three functions.
- Produces: `prepare_input(fname, spacing, auto_supercell=True)`; the `_input` dict gains keys `replicate` (tuple, usually `(1,1,1)`) and, only when replication fired, `supercell_tau` (float) and `supercell_widths` (np.ndarray). `data['volume']`, `mass`, `density`, `grid`, `nx/ny/nz` all describe the replicated cell automatically (no stage changes).

- [ ] **Step 1: Write the failing test** `test_prepare_input_tiny_cell_replicates` in `tests/test_supercell.py` (guarded `if not torch.cuda.is_available(): pytest.skip`): write a temp P1 cif to `tmp_path` — cubic cell 6.0 Å, a few Cu atoms (fractional coords 0.1–0.9 so tiling places them inside) — call `prepare_input(str(cif), 0.5)`; assert `rep == (2, 2, 2)` (tau = sigma_Cu(3.114)+3.73 = 6.844 > 6.0), coord count ×8, volume ×8 (`float(data['volume'])`); then `prepare_input(str(cif), 0.5, auto_supercell=False)` → `rep == (1, 1, 1)`, original volume. Also `test_prepare_input_no_op_on_healthy_cell`: cell 25 Å cubic → `(1,1,1)`.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/test_supercell.py -v -k prepare` — expect TypeError (`unexpected keyword 'auto_supercell'`) / missing `replicate` key.
- [ ] **Step 3: Implement:** move `UFF = force_fields.UFF().to('cuda')` so `sigmas` exist before grid creation; after `read_cif` and before tensor conversion: when `auto_supercell`, compute `atom_sigma_max = max UFF sigma over numbers` (CPU float), call `auto_supercell_counts`; when any `n_i > 1`, call `replicate_structure`, `prof.vprint(f"auto-supercell: min width {min(widths):.2f} A < tau {tau:.2f} A -> replicating {n1}x{n2}x{n3}")`, store the three keys; else store `replicate=(1,1,1)`. Update `run_one` (cli.py:329) to pass `auto_supercell=cfg.get('auto_supercell', True)`.
- [ ] **Step 4: Run** `PYTHONPATH=src python -m pytest tests/test_supercell.py -v` — all PASS.
- [ ] **Step 5: Commit** `git commit -am "supercell: prepare_input replicates deficient cells before grid construction"`

### Task 3: CLI flag, config, summary line

**Files:**
- Modify: `src/gporeu/cli.py` (`DEFAULT_CONFIG` at :260, argparse section ~:706, config override block ~:752, `format_summary` after the `cell` line ~:390)
- Modify: `src/gporeu/settings.example.json`
- Test: append to `tests/test_supercell.py`

**Interfaces:**
- Consumes: `data['replicate']`, `data['supercell_tau']`, `data['supercell_widths']` from Task 2.
- Produces: config key `auto_supercell` (bool, default `True`); CLI flag `--no-auto-supercell`; report line `  auto-supercell   : 2x2x1 (min width 4.96 < tau 7.74 A)` present iff replication fired.

- [ ] **Step 1: Write failing tests:**
  - `test_default_config_has_auto_supercell`: `DEFAULT_CONFIG['auto_supercell'] is True`.
  - `test_cli_flag_sets_config` (CUDA-guarded): run `main([str(tiny_cif), '--no-auto-supercell', '-o', str(outdir), '-q'])` on the same tiny 6 Å cif written to `tmp_path`; assert the run succeeds and (capture stdout / read `*.summary`) contains no `auto-supercell` line but the atoms count is un-replicated; and `main([...same cif, '-o', ..., '-q'])` without the flag → its summary contains `auto-supercell` and `2x2x2`.
- [ ] **Step 2: Run** `-k "config or flag"` — expect KeyError `auto_supercell` / missing summary line.
- [ ] **Step 3: Implement:** add `'auto_supercell': True,` to `DEFAULT_CONFIG`; argparse: `ap.add_argument('--no-auto-supercell', dest='auto_supercell', action='store_false', default=None, help='do not auto-replicate cells narrower than the probe contact diameter')`; override block: `if args.auto_supercell is False: cfg['auto_supercell'] = False`. In `format_summary`, right after the `cell` row block, when `tuple(data.get('replicate', (1, 1, 1))) != (1, 1, 1)` append:
      `f'  auto-supercell   : {n1}x{n2}x{n3} (min width {min(widths):.2f} < tau {tau:.2f} A)'` using the stored `supercell_tau` / `supercell_widths`. Mirror the key in `settings.example.json`.
- [ ] **Step 4: Run the full file**: `PYTHONPATH=src GPOREU_TEST_CIF_DIR=/localscratch/danstine/home/workspace/for_fatima/dev/cif_files python -m pytest tests/test_supercell.py tests/test_cli_plan.py tests/test_end_to_end.py -v` — all PASS (WEI references unchanged: widths 11.84/9.71/9.58 pass tau).
- [ ] **Step 5: Commit** `git commit -am "supercell: auto_supercell config, --no-auto-supercell flag, summary line"`

### Task 4: End-to-end validation (no code changes)

**Files:** none (artefacts under `/localscratch/danstine/home/tmp/autosup_check/`)

**Interfaces:** Consumes: Tasks 1–3 finished; compiled PBMV oracle results from this investigation (Al unit-cell truth 0.1218 PBMV-rule / ≈0.086–0.089 converged GP-rule via 2x2x2 and 3x3x3 supercells).

- [ ] **Step 1:** Run the new build on `bad_comps/2014[Al][nan]3[ASR]1.cif` (python API, `grid_spacing=0.2`) — expect summary shows `auto-supercell : 2x2x1`, coord count 232, FFV within 0.08–0.10 and NOT ≈0.29.
- [ ] **Step 2:** Run `0000[Cd]...cif` — expect `auto-supercell : 2x2x1` and FFV ≈ 0.25–0.26 (vs 0.2802 un-replicated, PBMV 0.276 supercell-verified).
- [ ] **Step 3:** Re-run `2015[Cu]`, `2015[Zr]`, `PIM1.cif` at 0.2 — expect `replicate == (1,1,1)`, no summary line, FFV unchanged (0.7483 / 0.9268 / 0.3514).
- [ ] **Step 4:** Byte-compare WEI, IRMOF1, ZIF8 summaries before/after (0.4 Å, default config) — expect identical files. Log all outputs to `/localscratch/danstine/home/tmp/autosup_check/`.
