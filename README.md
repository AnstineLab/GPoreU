# GPoreU

GPU-accelerated pore characterization for porous crystals (MOFs and
related framework materials). From a CIF file, GPoreU computes:

* accessible **pore volumes** (helium soft probe + geometric) and
  gravimetric uptakes
* **percolation** flags / dimensionality for He, N2 and geometric probes
* **fractional free volume (FFV)** and **pore size distribution** (PSD)
* accessible **surface area** (Monte-Carlo SASA)
* **pore network**: H-maxima + watershed flooding, merged pore centers
* **PLD** (pore limiting diameter, per axis + connectivity dimension) and
  **LCD** (largest cavity diameter) via a winding-vector union-find on a
  Triton maximum spanning forest
* **CH4 interaction energy + gradient grids** with exact periodic image
  enumeration, and a 2D (energy, |gradient|) histogram

All stages run on CUDA (Triton kernels); a full characterization of a
~2k-atom supercell completes in well under a second on a modern GPU.

## Installation

Requires an NVIDIA GPU. Linux/x86 (Triton), Python >= 3.9, CUDA-enabled
PyTorch already installed or installable on your platform.

```bash
pip install .                    # console entry point: gporeu
# optional fallback CIF parser for symmetry-expanded CIFs:
pip install '.[cif-sym]'
```

> In an existing CUDA PyTorch environment whose Triton version has been
> set deliberately (e.g. a nightly pairing), install with
> `pip install --no-deps .`: dependency resolution otherwise re-locks
> Triton to the version pinned by the installed torch's metadata.
> GPoreU needs only `numpy` and CUDA-enabled `torch` (whose install
> itself provides a matching Triton).

## Command line

```bash
gporeu structure.cif                        # one structure
gporeu ./cifs/ -o results/                  # whole directory (batch)
gporeu ./cifs/ -m pld,porosity              # subset of methods
gporeu ./cifs/ -c settings.json --save-grids
gporeu MOF.cif -m energy --save-xyz       # energy/|grad| grid as .energy.xyz
gporeu MOF.cif -m ehist,acchist --hist-ebins=-16:0:2 --hist-gbins=0:100:25
                                          # custom 2D-histogram bins
gporeu --list-methods                       # methods + dependency graph
gporeu cif_files/IRMOF1.cif -m ehist --explain   # show resolved plan only
gporeu --init-config my_settings.json       # documented settings template
```

`INPUT` may mix CIF files and directories of CIF files; every structure is
processed independently (failures are reported, the batch continues).

Outputs per structure `NAME.cif` (in the output directory):

| file | contents |
|---|---|
| `NAME.summary` | formatted characterization report (also printed) |
| `NAME.grid`    | grid property arrays -- **only** with `--save-grids` (npz default, `--grid-format pt`, `compress` in settings) |
| `NAME_2dEH.npz`| the 2D histograms, **written by default** whenever `energy_histogram` or `access_energy_histogram` runs (opt out: `--no-2deh`). Keys per histogram: `<name>` = fraction of unit-cell volume per bin (open outer bins, sums exact: 1.0 / accessible fraction), `<name>_counts` = grid points, `<name>_e_edges`/`<name>_g_edges` = bin edges with `+-inf` at the open ends; `<name>` in {`energy_histogram`, `access_energy_histogram`} |
| `NAME.energy.xyz` | CH4 interaction energy and \|gradient\| per grid point as extended XYZ (`X x y z E \|grad\|`, kJ/mol) -- **only** with `--save-xyz`, requires the `energy_grid` method |

Grid arrays include: grid points, geo/He/N2 occupancies and access masks,
free-radius field, probe LJ energies, pore labels, pore-out field, CH4
energy/gradient fields when computed, and the 2D histogram matrices
(counts, fractional-volume fractions summing to 1, ±inf-sentinel bin
edges) when `energy_histogram` / `access_energy_histogram` ran.

### Cell validity: automatic supercell (default on, `--no-auto-supercell`)

Every stage measures distances to nearest periodic images by minimum image,
which is exact only below half a perpendicular cell width. Two rules keep the
analysed cell inside that guarantee, both reported in `NAME.summary`:

* **rule 2a (before the run):** axes whose perpendicular width `w_i` falls
  below `T = kappa_mi * (r_N2 + sigma_max/2)` (default `kappa_mi = 2.4`,
  `r_N2 = 1.82` A: the nitrogen probe reach, doubled because exactness holds
  only to half a width, plus 20 % margin) are replicated `ceil(T / w_i)`
  times. Calibration: measured-broken structures sit at width/reach ratios
  <= 2.0, verified-clean ones at >= 3.1, so healthy cells never replicate.
* **rule 2b (after the first pass):** the LCD is trustworthy only while every
  width covers it; if `LCD * lcd_margin` (default 1.1) exceeds an axis, that
  cell is replicated by the per-axis minimum and the pipeline reruns -- within
  a growth budget of `max_supercell_cells` total cells (default 8), and
  bounded to 3 rounds and an absolute 64 cells. A strongly skewed open
  framework can demand 4x4x4 = 64 copies just to trust a 17.5 A LCD -- a 64x
  lattice that exhausts ordinary GPUs -- so growth beyond the budget is
  skipped by default and the summary reports the analysed cell with a loud
  `lcd-supercell warning` note: the LCD is then a lower bound and the
  probe-volume figures carry minimum-image distortion (measured on the
  material of *Very large lattices* at 0.2 A: PLD 16.78 vs 16.86 A when
  uncapped, but He-accessible volume 0.212 vs 0.058 cm^3/g -- suspect, not
  just imprecise). Lift the budget with `--max-supercell-cells N` (the valid
  size is named in the warning); `0` lifts it to the absolute bound.

```
  auto-supercell   : 2x2x2 (min width 7.36 < threshold T 8.47 A)
  lcd-supercell    : 4x4x4 (LCD 10.02 A needs widths >= 11.0 A)
  lcd-supercell warning : LCD 17.53 A would need 4x4x4; growth capped at 8 cells (...)
```

`kappa_mi`, `lcd_margin` and `max_supercell_cells` are settings keys (see
`--init-config`).

### Very large lattices (open or strongly skewed structures)

The validity rules replicate the cell so every stage measures distances
exactly; a material with a very large LCD in a skewed cell (e.g. a
26.6 A rhombohedron of 3926 A^3, LCD 17.5 A, minimum interplanar
width 6.4 A)
ends up on 4x4x4 = 64 copies before analysis even starts. Since v1.4 the
default growth budget (8 cells) stops rule 2b short of that: the structure
analyses at the rule-2a size (2x2x2 here) in seconds with an
`lcd-supercell warning` naming the valid size; add `--max-supercell-cells 64`
when you need the exact figures. Cost scales
as spacing^-3 -- and on open frameworks (>50 % geometric void) the
connectivity bond list and the PLD winding working set add roughly
8 + 45 bytes per bond (bonds ~ 2-3 points) on top of the lattice.

All kernels address lattice points, bonds and the [3, E] winding planes
in 64-bit (verified end-to-end and by memory-gated boundary probes with
1.4e9-point lattices and 2.4e9-bond union-find graphs), and the per-bond
transients were minimized (strided pair columns straight into the
union-find, chunked pair construction and mask scatter -- bit-identical
results, several-fold lower peaks). The remaining requirement is
intrinsic: e.g. the above material peaks around ~30 GB at 0.2 A
(default spacing, ~20 s on a workstation GPU) and around ~60 GB at
0.16 A; 0.1 A needs a multi-hundred-GB device. If a run exhausts the
GPU it will say so clearly -- coarsen `--grid-spacing` to fit.

### Methods and automatic dependency resolution

User-facing methods are backed by pipeline steps; each method pulls in
exactly the steps it needs, executed in topological order:

```
grids -> connectivity -> psd        (pore size distribution / FFV)
      ->            -> network      (H-max + watershed pore network)
      ->            -> pld          (PLD + LCD, winding union-find)
      -> surface_area               (MC SASA)
      -> energy_grid -> energy_hist       (CH4 grids; 2D histogram)
                     -> access_energy_hist  (accessible-point 2D histogram)
```

Names (aliases in brackets): `porosity`, `percolation`, `ffv`,
`pore_size_distribution [psd]`, `surface_area [sa]`, `pore_network
[poregraph, network]`, `pld`, `lcd`, `energy_grid [energy]`,
`energy_histogram [ehist, 2d_energy_histogram]`,
`access_energy_histogram [acchist, acc_ehist]` (opt-in; not part of the
default set). Default: full characterization. Example: `-m ehist` runs only
`grids -> energy_grid -> energy_hist`; the pore graph is never built.

### Settings file

`gporeu --init-config my_settings.json` writes a fully documented
template (`settings.example.json` is also shipped in the package).
It defines method selection, grid spacing, RNG seed, probe overrides
(He / N2 / CH4 sigma & epsilon), PSD cycles/bins, pore-network wall
thickness and safe buffer, energy `rcut`/`delta`/`images`, histogram
bin specs (`hist.e_bounds` / `hist.g_bounds`, `[start, stop, step]` or
`null` / `"default"` = reference; CLI `--hist-ebins=MIN:MAX:STEP` /
`--hist-gbins=MIN:MAX:STEP`), and output
behavior. Command-line flags override the file.

Important: `energy.images` must stay `true` when any cell width is below
`2 * rcut` (exact image enumeration; minimum-image-only is wrong there).

### Exit codes

`0` success, `1` at least one structure failed, `2` no CUDA GPU found.

## Programmatic use

Runnable, annotated examples for both interfaces live in
[`examples/`](examples/README.md): single CIF and directory batches (Python
and CLI), method selection / turning calculations off, and grid dumps.
Quick version:

```python
from gporeu.cli import run_one, DEFAULT_CONFIG, format_summary
from pathlib import Path

data, steps, why, timings = run_one(Path('IRMOF1.cif'), DEFAULT_CONFIG)
print(format_summary(data, Path('IRMOF1.cif'), DEFAULT_CONFIG,
                     DEFAULT_CONFIG['methods'], steps, timings))
```

`data` is the pipeline dict (all intermediate grids and results).  The
package is grouped by function: stage modules `grid` (voxelization),
`percolate` (connectivity, percolation, volumes), `psd_ffv` (pore size
distribution / free volume), `surface_area`, `pore_graph` (pore network:
H-maxima, safe regions, watershed flooding), `pld` (PLD/LCD, including
the winding union-find engine) and `energy` (CH4 grids and 2D
histogram), plus `utils/` for code shared across stages: CIF and grid
preparation (`structure`), force-field tables (`force_fields`), Triton
union-find / maximum-spanning-forest primitives (`union_find`) and
opt-in diagnostics (`prof`).

## Method documentation

Detailed explainer documents - the scientific theory behind each
output, the exact routines and constants GPoreU uses, design
justifications, and the ordered function calls of each method - are in
[`docs/`](docs/index.md):

| method | doc |
|---|---|
| foundations (voxel grid, probe fields) | [docs/voxelization.md](docs/voxelization.md) |
| `porosity` | [docs/porosity.md](docs/porosity.md) |
| `percolation` | [docs/percolation.md](docs/percolation.md) |
| `ffv` | [docs/ffv.md](docs/ffv.md) |
| `pore_size_distribution` | [docs/pore_size_distribution.md](docs/pore_size_distribution.md) |
| `surface_area` | [docs/surface_area.md](docs/surface_area.md) |
| `pore_network` | [docs/pore_network.md](docs/pore_network.md) |
| `pld` | [docs/pld.md](docs/pld.md) |
| `lcd` | [docs/lcd.md](docs/lcd.md) |
| `energy_grid` | [docs/energy_grid.md](docs/energy_grid.md) |
| `energy_histogram` | [docs/energy_histogram.md](docs/energy_histogram.md) |

Worked example: [docs/examples/energy_histogram_bounds.md](docs/examples/energy_histogram_bounds.md)
— custom histogram bounds, fractional-volume export, reading `NAME.grid`.

## Reproducibility & diagnostics

Stochastic stages (PSD sampling, surface-area Monte-Carlo) are seeded per
structure (`seed`, default 0). `GPOREU_VERBOSE=1` re-enables stage
diagnostics; `GPOREU_PROFILE=1` prints pore-graph section timings.

Triton kernels are JIT-compiled once per kernel (structure sizes are
runtime values and never re-trigger compilation): expect a one-time
few-second compile on the first structure after installation or a
kernel change, then instant launches from the on-disk Triton cache
(`TRITON_CACHE_DIR`, default `~/.triton/cache`). Keep that directory
persistent (not ephemeral/scratch-erased) on clusters so batches skip
the compile entirely.

## Tests

```bash
pytest tests/                      # plan/logic tests always run;
                                   # end-to-end GPU test needs CIFs:
GPOREU_TEST_CIF_DIR=/path/to/cifs pytest tests/test_end_to_end.py
```

## License

Distributed under the terms of the [MIT License](LICENSE).
