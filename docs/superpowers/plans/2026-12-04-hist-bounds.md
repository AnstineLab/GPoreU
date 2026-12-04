# Configurable hist bounds + fractional-volume export — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users define the 2D CH4 energy histogram's bounds and bin widths on both axes (CLI + settings JSON), and export the histogram saved as fractional cell volume (sums exactly 1.0 for ehist; accessible fraction for acchist).

**Architecture:** Generalize the fixed-edge Triton kernels and their builders in `src/gporeu/energy.py` to take start/step/count parameters with OPEN outer bins; CLI in `src/gporeu/cli.py` parses `min:max:step` triples, defaults reproduce the reference binning bit-for-bit; counts/fractions/edges ride into the existing `NAME.grid` npz dump via `GRID_DUMP_KEYS`.

**Tech Stack:** Triton/CUDA kernels, torch, numpy, argparse, pytest (GPU env: `TRITON_CACHE_DIR=/localscratch/danstine/home/triton_cache CUDA_VISIBLE_DEVICES=1`, `GPOREU_TEST_CIF_DIR=/localscratch/danstine/home/workspace/for_fatima/dev/cif_files`; run `PYTHONPATH=src python -m pytest tests/`).

**Spec:** `docs/superpowers/specs/2026-12-04-hist-bounds-design.md`

## Global Constraints

- Reference defaults, verbatim: E bounds start -24.0, stop 0.0, step 2.0 (12 internal intervals -> 14 bins with open ends); G bounds 0.0, 112.0, 28.0 (4 intervals -> 5+? see note) — the open-bin generalization MUST reproduce the current `(5, 14)`-style flat-70 layout and per-bin counts EXACTLY when run with the defaults.
  NOTE (derive from code, do not assume): current energy id = `floor((E+24)/2)+1` clamped to [0,13]; id0 is the open under-bin (E<-24) and id13 the open over-bin (E>=0) — so 14 = 12 internal + 2 open = the general formula. Current gradient id = `floor(G/28)` clamped to [0,4] — start edge 0 means the under-bin is unreachable; the general formula gives G: 4 + open-over = 5 bins, and the open under-bin is merged (G >= 0 physically). Implement G with the same general 2-open-bin formula (NG = intervals + 2 = 6) **only if** the default-layout test can keep sum==ngrid; otherwise match exactly the reference: G bins = intervals + 1 with a one-sided open over-bin. THE DEFAULTS-REPRODUCE TEST DECIDES; pick the variant that reproduces v1.1 counts and sum(ngrid) exactly for BOTH kernels at defaults and document the choice.
- Triple validation: `stop > start >? 0?`, `step > 0`, all finite, `(stop-start)/step` whole within 1e-6 relative; else `ValueError('histogram bounds ...')`. `None` = reference default.
- Fractions are counts / TOTAL grid points (never renormalized). ehist fraction sum == 1.0 exactly (every point binned); acchist fraction sum == accessible fraction.
- Saved keys (both when `--save-grids`): `energy_histogram_counts`, `energy_histogram_fraction`, `energy_histogram_e_edges` (shape NE+1, sentinel `-inf` at [0] and `+inf` at [-1]), `energy_histogram_g_edges`; same names prefixed `access_energy_histogram_` for acchist. No CSV.
- New DEFAULT_CONFIG entry `'hist': {'e_bounds': None, 'g_bounds': None}` (null = reference); CLI `--hist-ebins` / `--hist-gbins` accept `MIN:MAX:STEP` and override.
- Version to **1.2.0**.

## Review Focus

1. Defaults unchanged: ehist run without any new flags must yield byte-identical counts and the same summary line format as v1.1 (regression risk: generalizing the hardcoded kernel constants).
2. CLI `min:max:step` parsing edge cases: negative starts (`-24:0:2`), nonnumeric junk, `step <= 0`, non-whole span — clear error, no silent reinterpretation.
3. Fraction denominators: ehist counts ALL grid points; acchist fractions ALSO over the full grid (sum = accessible fraction, NOT 1.0). Mixing the two is the trap.
4. Edges arrays in the npz must make the open bins explicit (`-inf`/`+inf` sentinels) or a reader will silently mislabel the edge columns.
5. Settings JSON vs CLI precedence: `--hist-ebins` beats `hist.e_bounds` in the JSON; JSON `null` keeps reference; both absent reference.

---

### Task 1: Parameterized histogram kernels and builders (`energy.py`)

**Files:**
- Modify: `src/gporeu/energy.py` (`histogram_2d_kernel` ~363-430, `build_2d_energy_histogram` ~559+, the access kernel ~700-904 and `build_2d_energy_histogram_access` signatures)
- Test: `tests/test_hist_bounds.py` (new; GPU section like other suites' importorskip pattern)

**Interfaces:**
- Produces:
  - `hist_bins(triple) -> (start: float, step: float, n_intervals: int, edges_full: np.ndarray)` — validation per Global Constraints; `edges_full = [-inf, start, start+step, ..., stop, +inf]` (length n_intervals + 3? NO: edges_full has one entry per bin boundary: `[-inf] + arange(start, stop+step/2, step) + [+inf]`, so len == n_bins + 1 with n_bins = n_intervals + 2).
  - `build_2d_energy_histogram(energies, gradients, e_bounds=None, g_bounds=None) -> (counts, fraction, e_edges, g_edges)` (torch tensors; counts int32 flattened row-major (NG, NE) reshaped? keep CURRENT flattened-70-at-kernel then reshaped to the same shape v1.1 exposes via `data['energy_histogram'].shape` — CHECK CURRENT SHAPE at implementation time and keep it identical at defaults).
  - `build_2d_energy_histogram_access(..., e_bounds=None, g_bounds=None)` returning counts, fraction (denominator = ALL grid points), accessible count, edges.
 - Kernel scalars passed as regular (non-constexpr) args consistent with `do_not_specialize` policy.

- [ ] **Step 1: Write failing tests** `tests/test_hist_bounds.py`:
  - `test_defaults_reproduce_reference`: random synthetic field (fixed seed, energies uniform [-40, 10], gradients |N(0,40)|), CUDA tensors; assert builder-with-None counts equal elementwise a python reference of the v1.1 formulas (energy: `clip(floor((E+24)/2)+1, 1..12)`, E<-24 -> 0, E>=0 -> 13; gradient: `clip(floor(G/28), 0..3)`, G>=112 -> 4 — flatten with the kernel's exact index formula you read at implementation time), shape identical to v1.1, and `fraction.sum() == 1.0` (rtol 0 — counts/ngrid, all points counted: use torch.allclose atol 1e-6).
  - `test_custom_bounds_open_ends_sum_to_one`: e_bounds=(-10.0, 0.0, 2.5), g_bounds=(0.0, 50.0, 15.0): every synthetic point lands in exactly one bin; counts.sum() == ngrid; fraction sum 1.0; a hand-placed point at E=-12 sits in the open under-bin, E=+3 in the open over-bin (construct the tiny array explicitly rather than relying on the random draw).
  - `test_hist_bins_validation`: raises ValueError on (0,10,-1), (10,0,1), (0,10,3), nan step, text.
- [ ] **Step 2: RED** (`PYTHONPATH=src python -m pytest tests/test_hist_bounds.py -q`): import error / missing kwargs.
- [ ] **Step 3: Implement** `hist_bins` + kernel parameterization + builder signatures in `energy.py` per the interfaces and the NOTE (defaults reproduce v1.1 exactly; THE REPRODUCE TEST IS THE ARBITER of the 5-vs-6 gradient-bin question). The access variant keeps its accessibility filter; only the denominator convention is explicit now.
- [ ] **Step 4: GREEN** this file's tests AND `PYTHONPATH=src python -m pytest tests/ -q` full suite green INCLUDING any existing ehist summary tests (update their expectations only if they asserted the old tuple arity of the builder return — adjust call sites in cli.py minimally so the suite stays green in this commit).
- [ ] **Step 5: Commit** `feat: parameterizable 2D energy-histogram kernels with open-end bins`

---

### Task 2: CLI flags, config, npz export, summary (`cli.py`)

**Files:**
- Modify: `src/gporeu/cli.py` (argparse block ~790-820; DEFAULT_CONFIG ~260; `_step_energy_hist`/`_step_access_energy_hist` ~124-143; `GRID_DUMP_KEYS`; `format_summary` ~597-617)
- Test: `tests/test_hist_bounds.py` (append CLI-level tests)

**Interfaces:**
- Consumes: Task 1 builders + `hist_bins`.
- Produces: `_parse_hist_triple('a:b:c') -> tuple[float,float,float] | None` (`None` for None/`'default'`); CLI flags `--hist-ebins`, `--hist-gbins`; cfg `hist.e_bounds`/`hist.g_bounds`; data keys `energy_histogram_fraction`, `energy_histogram_e_edges`, `energy_histogram_g_edges`, and the `access_energy_histogram_*` quartet; GRID_DUMP_KEYS extended by the eight new file keys (edges stored as tensors so the generic dumper serializes them).

- [ ] **Step 1: Failing tests**: parse unit tests (negative start `-24:0:2`; `'default'`/None -> None; `'a:b'` raises SystemExit/ValueError via main; step 0 raises). GPU e2e on a small porous cif from CIF_DIR (pattern: existing tests; IRMOF1 is fine at `--grid-spacing 0.8` to keep it fast): run `main([cif, '-m', 'ehist,acchist', '--grid-spacing', '0.8', '--save-grids', '--hist-ebins', '-20:0:4', '-o', out])`; load `NAME.grid`; assert `energy_histogram_fraction.sum() == approx(1.0, abs=1e-6)`, `access_energy_histogram_fraction.sum() <= fraction(1)` and equals accessible count / ngrid, edges arrays have `-inf/+inf` sentinels; summary text contains the custom bounds. Precedence test: JSON settings with e_bounds X + CLI flag e_bounds Y -> histogram matches Y.
- [ ] **Step 2: RED.**
- [ ] **Step 3: Implement** argparse args (store strings; parse in main into cfg override dict deep-merged onto DEFAULT_CONFIG['hist']); steps pass cfg triples to the builders and stash counts/fraction/edges tensors in `data`; GRID_DUMP_KEYS gets the new mappings; summary lines report bounds used and fraction sums (keep v1.1 line prefix `CH4 2D histogram` so existing greps survive; append the bounds+fraction info).
- [ ] **Step 4: GREEN** module tests then full suite.
- [ ] **Step 5: Commit** `feat: --hist-ebins/--hist-gbins and settings hist bounds; fractional histogram in grids npz`

---

### Task 3: Docs, settings template, release v1.2.0

**Files:**
- Modify: `src/gporeu/settings.example.json` (new `"hist"` block with `_hist` comment documenting null/reference semantics and open-end bins), `README.md` (repo: method-list line + a short "custom histogram bounds" example), `pyproject.toml` + `src/gporeu/__init__.py` (1.1.0 -> 1.2.0)
- External: update the /localscratch/danstine/home/workspace/for_fatima/dev/README.md recipe 5 to the one-command form.

**Interfaces:** none new.

- [ ] **Step 1: Update docs/example/template/version** (no test; verify `gporeu --init-config` output includes `hist` after reinstall... check pre-install via `PYTHONPATH=src` instead).
- [ ] **Step 2: Verification battery** (GPU env):
  a. `gporeu cif_files/WEI.cif -m ehist --grid-spacing 0.4 -o /tmp/v12a` — summary line shows reference bounds, fraction sum 1.0000; compare counts identity with the same structure pre-change (Task 1's reproduce test is the authoritative proof; here eyeball the summary).
  b. `gporeu cif_files/IRMOF1.cif -m ehist,acchist --grid-spacing 0.5 --hist-ebins -18:2:2 --hist-gbins 0:120:20 --save-grids -o /tmp/v12b` — npz fraction sum == 1.0, acchist sum == accessible fraction.
  c. full pytest suite green.
- [ ] **Step 3: Commit** `release: v1.2.0 configurable histogram bounds and fractional-volume export`
- [ ] **Step 4: (after partner approval) merge to main, push, `pip install .`, smoke** the b-command with the installed `gporeu` and refresh the external README recipe 5.

## Self-review notes
- Spec coverage: §2 rules -> T1 (bins/kernels/fractions), T2 (flags/config/npz/summary), T3 (docs/version). §3 non-goals respected (no CSV).
- RF coverage: RF1 T1 reproduce-test; RF2 T2 parse tests; RF3 T2 sums asserts; RF4 T2 sentinel assert; RF5 T2 precedence test.
