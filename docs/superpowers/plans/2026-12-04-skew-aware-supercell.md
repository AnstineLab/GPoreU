# Skew-aware auto-supercell (v2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the τ = σ_max + 3.73 auto-supercell trigger with a minimum-image validity rule `w_i >= kappa_mi·(r_N2 + σ_max/2)` and add a post-hoc LCD validity iteration that replicates the cell after the first pass when the measured LCD exceeds the cell's own distance-validity guarantee.

**Architecture:** Rule 2a lives exactly where v1's lives (pure-CPU `auto_supercell_counts` + the hook in `prepare_input`, `src/gporeu/utils/structure.py`). Rule 2b lives in the CLI driver `run_one` (`src/gporeu/cli.py`): run the pipeline once, check `lcd` against the widths of the used cell, reprepare with larger forced replication, rerun — bounded rounds, bounded cell size, warnings on the caps. Summary lines come from recorded replicate tuples.

**Tech Stack:** Python, numpy, torch/CUDA pipeline behind it, pytest. Run tests: `PYTHONPATH=src python -m pytest tests/` (GPU env with `TRITON_CACHE_DIR=/localscratch/danstine/home/triton_cache CUDA_VISIBLE_DEVICES=1` for any test that builds tensors).

**Spec:** `docs/superpowers/specs/2026-12-04-skew-aware-supercell-design.md`

## Global Constraints

- kappa_mi default **2.4**; n2_probe_radius default **1.82** Å; lcd_margin default **1.1**; LCD iteration round cap **3**; final replicate product cap **64** (spec §2, §4).
- The threshold formula is `T = kappa_mi * (n2_probe_radius + atom_sigma_max / 2)` where `atom_sigma_max` is GP's UFF **full** sigma (e.g. 3.43 for C) — the `/2` is explicit (spec §3 footnote semantics: R = probe radius + framework radius).
- Replication stays minimal per axis: `n_i = ceil(threshold / w_i)` (epsilon `1e-12` before ceil, as v1), one attribute per lattice direction; never replicate an axis that already passes.
- `--no-auto-supercell` disables BOTH rules (2a and 2b); the feature remains one switch.
- No atom-count caps are introduced for rule 2a (v1 decision unchanged); the 64-product cap governs rule 2b replication growth only, and is checked on the FINAL replicate tuple (auto ∘ forced).
- Version bump to **1.1.0** in the final task.

## Review Focus

1. Cell where rule 2a fired AND rule 2b later forces more replication — summary must show `auto-supercell` (rule-2a replicate) and `lcd-supercell` (the extra forced replicate) lines each with their own AxBxC, not a mangled combined one.
2. Config overrides `kappa_mi` / `lcd_margin` (JSON config or dict passed to `run_one`) must reach the formulas — a silently ignored knob ships a constant users cannot tune.
3. `--no-auto-supercell` (cfg `auto_supercell=False`) with a bad LCD must NOT iterate (users who disabled the feature keep byte-identical v1-off behaviour apart from the tau text).
4. LCD method absent (`pld` only returns `lcd`; run a config without either) — the 2b loop must be inert, no warnings, no `lcd-supercell` line.
5. Product-cap hit (pathological LCD forcing replicate product > 64) — keep the last valid cell, emit exactly one `lcd-supercell warning` line, still report results.

---

### Task 1: Validity-rule threshold in `auto_supercell_counts`

**Files:**
- Modify: `src/gporeu/utils/structure.py:372-390` (`auto_supercell_counts`)
- Modify: `tests/test_supercell.py` (update v1 expectation tests, add v2 tests)

**Interfaces:**
- Produces: `auto_supercell_counts(cell, atom_sigma_max, kappa_mi=2.4, n2_probe_radius=1.82) -> (replicate, tau, widths)` — same return shape as v1; `tau` now the spec §2a threshold T. The old `max_probe_sigma` keyword is REPLACED (no back-compat shim: in-repo callers only).

- [ ] **Step 1: Update the existing failing tests and add new ones** in `tests/test_supercell.py`:

```python
def test_counts_v2_tau_formula():
    rep, tau, widths = auto_supercell_counts(np.diag([9.0, 9.0, 9.0]),
                                             atom_sigma_max=3.431)
    assert tau == pytest.approx(2.4 * (1.82 + 3.431 / 2))          # 8.4732
    assert rep == (1, 1, 1)                                          # 9 > tau

def test_counts_v2_yefnec_fires():
    # YEFNEC: rhombohedral a=9.026, all angles 60 deg, sigma_max 3.43.
    C = np.array([[9.026, 0.0, 0.0],
                  [4.513, 9.026 * np.sqrt(3.) / 2, 0.0],
                  [4.513, 9.026 * np.sqrt(3.) / 6,
                   9.026 * np.sqrt(2. / 3.)]])
    rep, tau, widths = auto_supercell_counts(C, atom_sigma_max=3.431)
    assert float(widths.min()) == pytest.approx(7.36, abs=0.02)
    assert rep == (2, 2, 2)          # T = 8.47 > w = 7.36

def test_counts_v2_healthy_cells_quiet():
    # PIM1 (43.8569 cube), MECVUM-class w=11.98, Cu-class w=22.2: silent.
    sigma = 4.235                    # Zr-containing pacman structures
    for cell in (np.diag([43.8569] * 3), np.diag([12.0, 12.0, 12.0]),
                 np.diag([22.2, 25.7, 25.7])):
        assert auto_supercell_counts(cell, atom_sigma_max=sigma)[0] == (1,1,1)

def test_counts_v2_boundary_and_knob():
    tau_T = 2.4 * (1.82 + 4.01 / 2)
    # width EXACTLY tau passes (epsilon semantics preserved) ...
    assert auto_supercell_counts(np.diag([tau_T] * 3), atom_sigma_max=4.01)[0] == (1, 1, 1)
    # ... and a user-raised kappa reaches the formula (Review Focus 2):
    rep, tau2, _ = auto_supercell_counts(np.diag([12.0] * 3), atom_sigma_max=4.01,
                                         kappa_mi=1.1)
    assert tau2 == pytest.approx(1.1 * (1.82 + 4.01 / 2)) and rep == (1, 1, 1)
```

Rewrite the four pre-existing v1 tests (`test_counts_al_like`, `test_counts_tiny_cube`, `test_counts_large_isotropic`, `test_counts_exact_tau_boundary`) to the new signature/values — e.g. `atom_sigma_max=4.008, np.diag([13., 4.96, 8.18])` now gives T = 2.4·(1.82+2.004) = 9.178 and rep `(1, 2, 2)` — keeping each test's original *intent* (skewed axis, tiny cube, large isotropic, exact boundary) retargeted at v2 arithmetic computed from the formula, and drop the `max_probe_sigma` kwarg usage in favour of `kappa_mi`.

- [ ] **Step 2: Run tests, verify they fail** — `PYTHONPATH=src python -m pytest tests/test_supercell.py -v`; expected: the v2 tests fail (unexpected keyword `kappa_mi` or wrong tau), the rewritten ones fail on values.

- [ ] **Step 3: Implement** in `src/gporeu/utils/structure.py`: replace signature/body per the interface above — `tau = float(kappa_mi) * (float(n2_probe_radius) + float(atom_sigma_max) / 2.0)`, widths and the epsilon'd `ceil(tau / w)` replication unchanged; rewrite the docstring to state the measured guarantee (MI distances exact only below w/2; FFV consumes reach r_N2 + σ_max/2; kappa = 2.4 = factor 2 + 20 % margin, spec §2a/§3). Also update the caller in `prepare_input` (`src/gporeu/utils/structure.py:444`) which still calls positionally `auto_supercell_counts(cell, atom_sigma_max)` — the call still works with the new defaults; adjust its logged message to `A < threshold T {tau:.2f} A`.

- [ ] **Step 4: Run tests, verify pass** — `PYTHONPATH=src python -m pytest tests/test_supercell.py -v`; then full suite `PYTHONPATH=src python -m pytest tests/` with GPU env — all green (v1 end-to-end tests that assert old replicate lines, e.g. in `test_end_to_end.py`, get their expectations updated to the same v2 arithmetic — compute from the formula, never from an arbitrary edit).

- [ ] **Step 5: Commit** `git commit -am "feat: minimum-image validity rule (w >= kappa*(r_N2 + sigma_max/2)) replaces contact tau"`

---

### Task 2: `prepare_input` accepts a forced replicate tuple

**Files:**
- Modify: `src/gporeu/utils/structure.py` (`prepare_input`, ~419-521)
- Modify: `tests/test_supercell.py` (CPU-level replication-composition unit checks stay in Task 1's file; here add a tiny synthetic-CIF check in `tests/test_cli_plan.py` or reuse tmp_path)

**Interfaces:**
- Consumes: Task 1's `auto_supercell_counts`.
- Produces: `prepare_input(fname, spacing, auto_supercell=True, forced_replicate=None, kappa_mi=2.4)` — `forced_replicate` is a 3-tuple of per-axis integer replications of the ORIGINAL cell; final replication = elementwise `max(auto, forced)`; `None` behaves exactly as before. Always records (new keys, even when nothing replicated): `_input['auto_replicate']`, `_input['forced_replicate']`, `_input['cell_widths0']` (widths of the UNreplicated base cell, float3 array), `_input['used_widths']` (widths of the FINAL cell), and keeps `supercell_tau`/`supercell_widths` as v1 records them (pre-replication widths of the base cell when rule 2a fired).

- [ ] **Step 1: Write the failing test** — build a synthetic orthorhombic CIF in tmp_path (few atoms, widths ~5 Å so rule 2a fires), call `prepare_input` twice on GPU env: once plain (assert `auto_replicate == used product per formula`, `forced_replicate == (1,1,1)`), once with `forced_replicate=(4,1,1)` (assert the final structure atom count matches elementwise-max replication, `used_widths` ≈ 4× base on axis 0, `forced_replicate` recorded verbatim). Assert `auto_supercell=False, forced_replicate=(1,1,1)` reproduces v1-off (no replication, `_input` keys present with inert values).

- [ ] **Step 2: Run, verify fail** (`unexpected keyword forced_replicate`).

- [ ] **Step 3: Implement** in `prepare_input`: after computing `replicate` from rule 2a, `replicate = tuple(max(a, f) if forced_replicate else a for a, f in zip(replicate, forced_replicate or ()))` (written cleanly); record the four keys above (`used_widths` from the final `cell` via `cell_widths`); pass `kappa_mi` through to `auto_supercell_counts`. vprint only when rule 2a drives replication (message as in v1), never for `forced_replicate` (the CLI logs that, Task 3).

- [ ] **Step 4: Run, verify pass**; full suite green.

- [ ] **Step 5: Commit** `git commit -am "feat: prepare_input forced_replicate composition with auto-supercell"`

---

### Task 3: LCD validity iteration loop in `run_one`

**Files:**
- Modify: `src/gporeu/cli.py` (`run_one` ~316-360, `DEFAULT_CONFIG` ~260-277, module consts near top)
- Modify: `tests/test_cli_plan.py` (config-key presence tests)

**Interfaces:**
- Consumes: Task 2's `prepare_input(..., forced_replicate=..., kappa_mi=...)`.
- Produces: after `run_one`, `data['lcd_supercell_replicate']` exists (tuple) iff rule 2b changed the cell; vprint/summary inputs ready for Task 4. New module constants `MAX_LCD_ROUNDS = 3`, `MAX_LCD_CELLS = 64`; new `DEFAULT_CONFIG` keys `'kappa_mi': 2.4`, `'lcd_margin': 1.1` (Review Focus 2 — `--config` JSON inherits via `deep_merge`).

- [ ] **Step 1: Write the failing tests** in `tests/test_cli_plan.py`:
  - `DEFAULT_CONFIG` contains `kappa_mi == 2.4` and `lcd_margin == 1.1`; `load_config` of a JSON `{"kappa_mi": 1.0}` yields `1.0` and retains `lcd_margin`.
  - Behaviour test on the YEFNEC cif (`GPOREU_TEST_CIF_DIR`, same fixture pattern existing GPU tests use): run `cfg = {**DEFAULT_CONFIG, 'methods': ['porosity','ffv','pld'], 'grid_spacing': 0.2}` and assert (a) `data` carries `lcd_supercell_replicate` (YEFNEC's 1×1-rule-2a→2×2×2 LCD must trip 2b or document otherwise from the measured 7.00 Å vs 18.04 w: expected `assert 'lcd_supercell_replicate' not in data or data['lcd_supercell_replicate'] == (1,1,1)` — 2a at (2,2,2) with used_widths 14.7 already satisfies LCD·1.1, so 2b is INERT here; keep as written to pin it), (b) same cfg with `auto_supercell=False`, `grid_spacing: 0.5` (coarse, fast) on the same cif DOES produce `lcd_supercell_replicate` present and `> (1,1,1)` (rule-2a off, LCD ≈ 12 Å forces growth), and (c) `'methods': ['porosity']` run has no such key and emits no warning (Review Focus 4).
  - Oscillation/cap paths are unit-tested at loop level via an injectable seam: factor the decision into `def _lcd_next_replicate(widths0, lcd, margin, current, cap=MAX_LCD_CELLS) -> tuple | None` (pure function, next forced replicate or None) and test it directly: returns `ceil`-minimal per-axis multipliers from base widths; `None` when satisfied; `None` + warning path when the new product exceeds `cap`; never shrinks (`>=` current elementwise).

- [ ] **Step 2: Run, verify fail.**

- [ ] **Step 3: Implement** in `cli.py`: extract the current body of `run_one` (after `prepare_input`) into `_execute(cif_path, cfg, forced_replicate)` returning the 4-tuple (knobs/steps/timings logic untouched); new `run_one` loop:

```python
forced = None
for round_i in range(MAX_LCD_ROUNDS + 1):
    data, steps, why, timings = _execute(str... , cfg, forced)
    if not cfg.get('auto_supercell', True) or 'lcd' not in data:
        break
    nxt = _lcd_next_replicate(data['cell_widths0'], float(data['lcd']),
                              float(cfg.get('lcd_margin', 1.1)), forced)
    if nxt is None or nxt == forced:
        break                      # satisfied (or cap-hit warning already printed)
    forced = nxt
```

`cell_widths0` = base-cell widths recorded always by prepare_input in Task 2 — add that key there if its absence surfaces (one-line addition, same pattern as `used_widths`). On round-cap exhaustion or the product cap, `prof.vprint` one `lcd-supercell warning: ...` line (Review Focus 1/5) and keep the LAST computed data (reporting continues). Record `data['forced_replicate']` for the summary (Task 4 consumes `data['lcd_supercell_replicate']` = value of `forced` when not None — set once after the loop).

- [ ] **Step 4: Run, verify pass**; full suite green (existing end-to-end FFV/PLD tests on valid cells must stay byte-identical numbers — 2b inert there).

- [ ] **Step 5: Commit** `git commit -am "feat: post-pass LCD validity iteration (bounded replicate-and-rerun)"`

---

### Task 4: Summary lines + backtick-verified release

**Files:**
- Modify: `src/gporeu/cli.py` (`format_summary` ~400-415)
- Modify: `pyproject.toml` (version → 1.1.0), `README.md` (rule text)
- Verify: this repo's more_bad/bad_comps backtest (external data, commands below)

**Interfaces:**
- Consumes: Tasks 1-3 recorded keys.
- Produces: summary gains an `lcd-supercell     : AxBxC (LCD x.xx A needs cells >= y.y A)` line when `data['lcd_supercell_replicate']` is a non-identity tuple, and the existing `auto-supercell` line now prints the RECORDED `auto_replicate` tuple (not recomputed), so both lines stay correct when 2b also fired (Review Focus 1).

- [ ] **Step 1: Write the failing summary-format test** (in `tests/test_cli_plan.py`): fabricate a minimal `data` dict (pattern: existing format tests if any; else a small stub dict with the keys `format_summary` touches — mirror one produced by a real run on the tiny synthetic cif) asserting: with `auto_replicate=(2,2,2)`, `forced_replicate=(4,4,2)` → both lines present with those tuples; with `forced_replicate=(1,1,1)` → no `lcd-supercell` line.

- [ ] **Step 2: Run, verify fail. Step 3: Implement** the two format branches. **Step 4: Green; full suite green.**

- [ ] **Step 5: README + version.** README: describe rule 2a (minimum-image validity, formula + where κ sits calibrated: broken samples measure ≤ 2.0, healthy ≥ 3.1, spec §3) both rule lines in the summary example, and the LCD iteration caps. `pyproject.toml` `1.0.1` → `1.1.0`.

- [ ] **Step 6: Backtest verification (expected values from spec §3, GPU env):**

```bash
gporeu --grid-spacing 0.2 --methods ffv,pld \
  /localscratch/danstine/home/workspace/for_fatima/dev/more_bad/YEFNEC_FSR_pacman.cif
# expect: auto-supercell 2x2x2 fired; FFV 0.694 +- 0.01; PLD 5.4 +- 0.1;
#         no lcd-supercell line at 0.2/0.25 spacing (2b inert, spec §3) 
gporeu --grid-spacing 0.25 /localscratch/danstine/home/workspace/for_fatima/dev/bad_comps/2015[Zr][spn]3[ASR]1.cif
# expect: rule 2a silent (w 32.1 >= 9.5); 2b iterates; final replicate product
#         <= 64; reported LCD ~= 33.4 +- 0.5 (was 37.6 at 1x1)
gporeu --grid-spacing 0.2 /localscratch/danstine/home/workspace/for_fatima/dev/PIM1/PIM1.cif
# expect: NOTHING fires; FFV 0.5233 +- 0.002; byte-equal v1-off
```

Any expectation missed → STOP and report deltas, do not tune constants to fit (spec §3 calibration is the arbiter).

- [ ] **Step 7: Commit** `git commit -am "release: v1.1.0 skew-aware minimum-image supercell"`

---

## Notes for the implementer

- `atom_sigma_max` is the **full** UFF sigma; the formula's `/2` converts to radius. Do not "correct" it by removing `/2` somewhere else.
- Rule 2b compares `lcd` (diameter) to per-axis widths with requirement `final_width_i >= lcd_margin * LCD` (spec §2b).
- All iteration happens through `prepare_input` on the ORIGINAL cif — never re-replicate an already-replicated in-memory structure (composition lives in one place).
