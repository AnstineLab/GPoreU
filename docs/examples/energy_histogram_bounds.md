# Worked example: custom 2D energy-histogram bounds

*Applies to the CLI methods `energy_histogram` (`ehist`) and
`access_energy_histogram` (`acchist`); method theory lives in
[../energy_histogram.md](../energy_histogram.md).*

The 2D CH4 (energy x |gradient|) histogram defaults to the PBMV-era
reference binning (energy 2 kJ/mol wide over [−24, 0), |gradient|
28 kJ mol⁻¹ Å⁻¹ over [0, 112)). Two flags replace either axis with your
own tiling; the histogram is then **saved into `NAME.grid` in
fractional cell-volume units** — bins are fractions of the total cell,
so the matrix sums to exactly 1.0 by construction, whatever bounds you
pick.

## 1. Defaults — nothing to configure

```bash
gporeu cif_files/IRMOF1.cif -m ehist --grid-spacing 0.4 -o out_ref/
```

```
CH4 2D histogram   : 274625 grid points -> (5, 14) (E x |grad E|);
                     E [-inf -24 .. 0 +inf] w 2, |G| [0 .. 112 +inf] w 28;
                     volume fractions sum 1.000000
```

`(5, 14)` = 5 gradient rows x 14 energy columns: 12 internal energy
bins plus one **open bin at each extreme** (`E < −24`, `E ≥ 0`), and an
open over-row at |grad| ≥ 112. Because nothing falls outside,
`sum = 1.0` *is* the statement "these are volume fractions of the cell".

## 2. Custom bounds on both axes

```bash
gporeu cif_files/IRMOF1.cif -m ehist,acchist --grid-spacing 0.5 \
    --hist-ebins=-18:2:2 --hist-gbins=0:120:20 --save-grids -o out_custom/
```

```
CH4 2D histogram   : 140608 grid points -> (7, 12) (E x |grad E|);
                     E [-inf -18 .. 2 +inf] w 2, |G| [0 .. 120 +inf] w 20;
                     volume fractions sum 1.000000
access CH4 2D hist   : accessible 65654/140608 points (46.7%, E < 0.00 kJ/mol)
                       -> (7, 12) bins; volume fractions over ALL grid points
                       (sum = accessible fraction) 0.466929
```

Notes on the syntax:

* `MIN:MAX:STEP` — the axis range and the bin width both come from the
  triple; the span must be a whole number of steps (clear error if not).
* **Equals form for negative starts**: `--hist-ebins=-18:2:2`, not
  `--hist-ebins -18:2:2` (argparse would read `-18:2:2` as a flag).
* The outermost bins stay **open** for any specification: everything
  below `MIN` and at/above `MAX` is counted, so volume is never silently
  dropped and the sum stays 1.0. Here the 12 energy columns are the
  open bin `E < −18`, ten internal 2 kJ/mol bins `[−18, 2)`, and the
  open bin `E ≥ 2`.
* The |gradient| axis (units kJ mol⁻¹ Å⁻¹) only gains an open *under*-row
  when `MIN > 0` (|grad| ≥ 0 always).
* CLI overrides the settings file; the JSON equivalent (see
  `gporeu --init-config`) is

  ```json
  "hist": {"e_bounds": [-18.0, 2.0, 2.0], "g_bounds": [0.0, 120.0, 20.0]}
  ```

  with `null` = reference constants.

## 3. Reading the exported histogram

Every histogram run writes `NAME_2dEH.npz` **by default** (no
`--save-grids` needed; that flag only adds the full `NAME.grid`), with
the same arrays under the summary names:

```python
import numpy as np
g = np.load('out_custom/IRMOF1_2dEH.npz')

f  = g['energy_histogram']                 # (7, 12) float64, sums to 1.0
c  = g['energy_histogram_counts']          # raw int64 counts, same shape
ee = g['energy_histogram_e_edges']         # [-inf, -18, ..., 2, +inf]
ge = g['energy_histogram_g_edges']         # [0, 20, ..., 120, +inf]
af = g['access_energy_histogram']          # sums to the ACCESSIBLE fraction
```

With `--save-grids`, `NAME.grid` carries the same data under
`energy_histogram_fraction` / `access_energy_histogram_fraction` (plus
`_counts` / `_e_edges` / `_g_edges`, and the legacy `*_normalized`
aliases):

```python
import numpy as np
g = np.load('out_custom/IRMOF1.grid')

f  = g['energy_histogram_fraction']          # (7, 12) float32, sums to 1.0
c  = g['energy_histogram_counts']            # raw int32 counts, same shape
ee = g['energy_histogram_e_edges']           # [-inf, -18, ..., 2, +inf]
ge = g['energy_histogram_g_edges']           # [0, 20, ..., 120, +inf]
af = g['access_energy_histogram_fraction']   # sums to the ACCESSIBLE fraction

print(f.shape, f.sum())                      # (7, 12) ~1.0
print(ee)                                    # ±inf sentinels = open bins
```

Layout: **rows step |grad E| upward, columns step E rightward**, and in
general **column `j` covers `[ee[j], ee[j+1])`** — including the two
outermost columns, whose `±inf` sentinels give them open reach (column
0 is the open `E < MIN` bin and the last column the open `E ≥ MAX` bin).
Example read-outs of the run above:

```python
marg = f.sum(axis=0)                 # energy marginal over |grad| rows
well_bound = marg[:4].sum()          # E < -12 kJ/mol (open + 3 internal cols)
unbound    = marg[10:].sum()         # E >= 0 (internal 0..2 col + open over)
print(round(well_bound, 4), round(unbound, 4))      # 0.0012  0.5331
```

Multiply a fraction by the unit-cell volume (CIF cell; also printed in
the summary report) for an actual volume.

`acchist` normalizes over the **full** grid too, so its sum (0.4669
above) is directly the accessible fraction of the cell — the two
histograms share one volume scale and can be subtracted or ratioed
bin-by-bin.

## 4. Choosing sensible bounds

The energy field spans a huge range inside the framework (overlapping
LJ walls → ≫ 0 kJ/mol), so glance at the percentiles first — the dumped
per-point fields make this a one-liner:

```python
E = g['ch4_energy_kJ_mol']                   # kJ/mol
print(np.round(np.percentile(E, [1, 25, 50]) , 1),
      f"p75={np.percentile(E, 75):.3g} p99={np.percentile(E, 99):.3g}")
# IRMOF1 @ 0.5 A: [-10.4 -4.9  11. ] p75=8.78e+03 p99=7.15e+10
```

IRMOF-1 keeps >50 % of its grid inside the repulsive wall (positive E —
framework interior), so `--hist-ebins=-18:2:2` puts the whole physically
interesting adsorption range into internal bins while the framework
volume piles into the open over-bin (~52 %). Deepen the range or add
bins only as far as your structures actually go, and keep the *same*
bounds across a screening batch so the fingerprints stay comparable.
