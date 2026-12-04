# Design: configurable 2D energy-histogram bounds + fractional-volume export (v1.2.0)

Date: 2026-12-04. Status: approved direction (both axes tunable, open-end bins,
npz-only save, acchist symmetry — partner rulings this session).

## 1. Motivation

The reference 2D (E x |grad E| histogram of CH4) uses hard-coded bin edges in
the Triton kernel (energy 2 kJ/mol over [-24, 0), |grad| 28 kJ/mol/A x 4).
Users need arbitrary bounds/bin widths, and the histogram must be *saved* in
fractional cell-volume units: summing all bins yields exactly 1.0 for `ehist`
(every grid point counted), and the accessible fraction for `acchist`.

## 2. Rule / interface

**Bin specification** (both axes, independent): a start:stop:step triple, e.g.
`--hist-ebins -24:0:2`, `--hist-gbins 0:112:28`. Internal edges
`np.arange(start, stop + step/2, step)`; outermost bins are OPEN:
bin 0 = everything < start, bin N+1 = everything >= last edge, so every point
counts and the fraction sums are exact. `stop > start`, `step > 0`, finite,
`stop-start` a whole multiple of `step` (tolerance 1e-6 relative — amended
from this section's original 1e-9 to match the plan and implementation), and
at most `HIST_MAX_INTERVALS = 100_000` internal intervals per axis (added in
review: valid-but-absurd triples must fail fast, not OOM the allocation),
else ValueError with a clear message. Defaults are the reference constants
(E: -24..0 by 2; G: 0..112 by 28), reproducing the v1.1 binning exactly.

**Outputs per histogram:** raw int32 counts (shape NG x NE flattened is
internal; array shape (NG, NE) with NE = internal+2 open bins, NG likewise);
and **fraction over ALL grid points** = counts / ngrid: `ehist` fractions sum
to 1.0; `acchist` fractions sum to the accessible-point fraction.

**Save:** into the `NAME.grid` npz whenever the histogram ran (requires
`--save-grids`, the existing mechanism): keys `energy_histogram_counts`,
`energy_histogram_fraction`, `energy_histogram_e_edges`,
`energy_histogram_g_edges` (edges arrays include the open-end sentinel
-values: [-inf, e0..ek, +inf]); same five keys prefixed
`access_energy_histogram_*` for acchist. No new file formats.

**Settings JSON:** `"hist": {"e_bounds": [-24.0, 0.0, 2.0], "g_bounds":
[0.0, 112.0, 28.0]}` under `DEFAULT_CONFIG['hist']` (null = reference
defaults); CLI flags override settings. Summary lines report the bounds used
and the sums (1.0000 / accessible fraction).

## 3. Non-goals

No new file formats (npz only, per ruling); no separate CSV; no renormalizing
to force sum 1 when dropping points (open bins make dropping impossible);
the 1D PSD histograms keep their own existing settings (`psd_bin_size` etc.).
