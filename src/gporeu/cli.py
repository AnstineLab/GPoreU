"""GPoreU command-line interface.

Run pore characterization on one CIF file or a whole directory of them.

    gporeu structure.cif
    gporeu ./cifs/ -o ./results --save-grids
    gporeu ./cifs/ -m pld,porosity -c settings.json
    gporeu ./cifs/ -q          # silent batch: files only, no terminal output
    gporeu --list-methods

The workflow is driven by a method registry: each user-facing METHOD is
backed by one or more pipeline STEPS, every step declares the steps it
depends on, and an automatically computed topological order guarantees the
values a method needs are produced before it runs.  Requesting e.g.
``energy_histogram`` transparently pulls in ``energy_grid`` and ``grids``.

Outputs per structure ``NAME``:
    NAME.summary   formatted characterization summary (always)
    NAME.grid      grid property dump (npz or pt, only with --save-grids)
    NAME.energy.xyz  CH4 energy / |gradient| grid as extended XYZ
                   (only with --save-xyz)
"""

import argparse
import io
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path


# ---------------------------------------------------------------------------
# Pipeline steps: name -> (required steps, runner)
#
# A runner takes the shared `data` dict (plus resolved config), executes one
# GPoreU stage, and updates the dict with its outputs.  The canonical order
# below is also the topological order of the dependency graph.
# ---------------------------------------------------------------------------

STEP_ORDER = [
    'grids',
    'connectivity',
    'psd',
    'surface_area',
    'network',
    'pld',
    'energy_grid',
    'energy_hist',
    'access_energy_hist',
]

STEP_REQUIRES = {
    'grids':        [],
    'connectivity': ['grids'],
    'psd':          ['grids'],
    'surface_area': [],                         # only needs prepared input
    'network':      ['connectivity'],          # ij_geo + geo_access
    'pld':          ['connectivity'],          # consumes ij_geo adjacency
    'energy_grid':  ['grids'],                 # evaluated on grid points
    'energy_hist':  ['energy_grid'],           # 2D histogram of E, |grad E|
    'access_energy_hist': ['energy_grid'],       # accessible-point histogram
}


def _step_grids(data, cfg):
    from .grid import all_grids_pbc
    data.update(all_grids_pbc(data))


def _step_connectivity(data, cfg):
    from .percolate import GPoreU_percolate
    data.update(GPoreU_percolate(data))


def _step_psd(data, cfg):
    from .psd_ffv import GPoreU_psd_ffv
    data.update(GPoreU_psd_ffv(data))


def _step_surface_area(data, cfg):
    import torch
    from .surface_area import GPoreU_SA
    nacc = data.get('n_access')
    kw = {}
    if nacc is not None:
        # network-restricted surface (N2-probe percolating network),
        # same lattice convention as the analysis grid
        lengths = torch.linalg.norm(data['cell'], dim=1)
        h = float(cfg['grid_spacing'])
        frac = (nacc.new_tensor([h, h, h], dtype=torch.float64)
                / lengths.double()).contiguous()
        kw = dict(network=nacc, frac_steps=frac,
                  dims=(int(data['nx']), int(data['ny']), int(data['nz'])))
    data.update(GPoreU_SA(data, **kw))


def _step_network(data, cfg):
    from .pore_graph import GPoreU_poreGraph
    out = GPoreU_poreGraph(data, safe_buffer=cfg['pore_network']['safe_buffer'])
    if out is not None and out is not data:
        data.update(out)


def _step_pld(data, cfg):
    from .pld import calculate_pld
    data.update(calculate_pld(data))


def _step_energy_grid(data, cfg):
    from .energy import calculate_energy_gradient
    e = cfg['energy']
    energies, gradients = calculate_energy_gradient(
        data['grid'], data['coord'], data['sigmas'], data['epsilons'],
        data['cell'], float(data['probe_sigma'].item()),
        float(data['probe_epsilon'].item()),
        rcut=e['rcut'], delta=e['delta'], images=e['images'])
    data['energies'] = energies
    data['gradients'] = gradients


def _parse_hist_triple(text):

    """Parse a 'MIN:MAX:STEP' histogram-bin spec; None/'default' -> None.

    Validates against the builder rules (energy.hist_bins) so a bad spec
    fails at the command line, not deep inside a kernel launch.
    """


    if text is None or str(text).strip().lower() in ('', 'default'):
        return None
    try:
        vals = tuple(float(v)
                     for v in str(text).replace(' ', '').split(':'))
        if len(vals) != 3:
            raise ValueError
    except ValueError:
        raise ValueError(f'histogram bins {text!r}: expected MIN:MAX:STEP')
    from .energy import hist_bins
    hist_bins(vals)            # span/step validation, raises ValueError
    return vals


def _hist_bounds(value):

    """Settings-JSON bound value -> builder triple or None.

        Mirrors the CLI semantics (ruling: ''/'default' = reference) for
        values that arrive through the settings file instead of
        _parse_hist_triple; other non-null values pass through for the
        builder's hist_bins to validate.
    """


    if isinstance(value, str) and value.strip().lower() in ('', 'default'):
        return None
    return value


def _step_energy_hist(data, cfg):
    import torch
    from .energy import build_2d_energy_histogram
    hb = cfg.get('hist') or {}
    hist, fraction, e_edges, g_edges = build_2d_energy_histogram(
        data['energies'],
        data['gradients'],
        e_bounds=_hist_bounds(hb.get('e_bounds')),
        g_bounds=_hist_bounds(hb.get('g_bounds')))
    data['energy_histogram'] = hist
    data['energy_histogram_fraction'] = fraction
    data['energy_histogram_normalized'] = fraction   # legacy alias
    data['energy_histogram_e_edges'] = torch.tensor(e_edges,
                                                    dtype=torch.float64)
    data['energy_histogram_g_edges'] = torch.tensor(g_edges,
                                                    dtype=torch.float64)


def _step_access_energy_hist(data, cfg):
    import torch
    from .energy import build_2d_energy_histogram_access
    threshold = float(cfg['energy'].get('access_threshold', 0.0))
    hb = cfg.get('hist') or {}
    hist, fraction, n_acc, e_edges, g_edges = (
        build_2d_energy_histogram_access(
            data['energies'],
            int(data['nx']), int(data['ny']), int(data['nz']),
            data['cell'], float(cfg['grid_spacing']),
            threshold=threshold,
            e_bounds=_hist_bounds(hb.get('e_bounds')),
            g_bounds=_hist_bounds(hb.get('g_bounds'))))
    data['access_energy_histogram'] = hist
    data['access_energy_histogram_fraction'] = fraction
    data['access_energy_histogram_normalized'] = fraction  # legacy alias
    data['access_energy_histogram_e_edges'] = torch.tensor(e_edges,
                                                           dtype=torch.float64)
    data['access_energy_histogram_g_edges'] = torch.tensor(g_edges,
                                                           dtype=torch.float64)
    data['access_energy_accessible_points'] = n_acc


STEP_RUNNERS = {
    'grids':        _step_grids,
    'connectivity': _step_connectivity,
    'psd':          _step_psd,
    'surface_area': _step_surface_area,
    'network':      _step_network,
    'pld':          _step_pld,
    'energy_grid':  _step_energy_grid,
    'energy_hist':  _step_energy_hist,
    'access_energy_hist': _step_access_energy_hist,
}

STEP_LABELS = {
    'grids':        'lattice grid construction',
    'connectivity': 'percolation + accessible volumes',
    'psd':          'pore size distribution / FFV',
    'surface_area': 'Monte-Carlo surface area',
    'network':      'pore network (H-max + watershed)',
    'pld':          'PLD / LCD (winding union-find)',
    'energy_grid':  'CH4 energy + gradient grid',
    'energy_hist':  '2D energy histogram (E, |grad E|)',
    'access_energy_hist': 'accessible-point 2D energy histogram',
}

# ---------------------------------------------------------------------------
# User-facing methods: name -> steps required, aliases, help text
# ---------------------------------------------------------------------------

METHODS = {
    'porosity': dict(
        steps=['connectivity'],
        help='helium + geometric accessible pore volumes (percolating) '
             'and gravimetric uptakes'),
    'percolation': dict(
        steps=['connectivity'],
        help='dimensionality / percolation flags for He, N2, geometric probes'),
    'ffv': dict(
        steps=['psd'],
        help='fractional free volume + probe-occupiable volume (N2 probe)'),
    'pore_size_distribution': dict(
        steps=['psd'], aliases=['psd'],
        help='pore size distribution from random probe sampling'),
    'surface_area': dict(
        steps=['surface_area'], aliases=['sa'],
        help='accessible surface area (MC SASA on 1.122*sigma_mix sphere)'),
    'pore_network': dict(
        steps=['network'], aliases=['poregraph', 'network'],
        help='pore network graph: H-maxima, watershed flooding, merged '
             'pore count and centers'),
    'pld': dict(
        steps=['pld'],
        help='pore-size limiting diameter per axis + connectivity dimension'),
    'lcd': dict(
        steps=['pld'],
        help='largest cavity diameter (computed by the PLD engine)'),
    'energy_grid': dict(
        steps=['energy_grid'], aliases=['energy'],
        help='CH4 interaction-energy and gradient grids (kJ/mol)'),
    'energy_histogram': dict(
        steps=['energy_hist'], aliases=['ehist', '2d_energy_histogram'],
        help='2D energy/|gradient| histogram (pulls in the CH4 energy grid)'),
    'access_energy_histogram': dict(
        steps=['access_energy_hist'], aliases=['acchist', 'acc_ehist'],
        help='2D energy/|gradient| histogram over probe-accessible points '
             'only; finite-difference |gradient| with no contribution from '
             'inaccessible neighbours'),
}

DEFAULT_METHODS = ['porosity', 'percolation', 'ffv', 'pore_size_distribution',
                   'surface_area', 'pore_network', 'pld', 'energy_histogram']

METHOD_ALIASES = {}
for _m, _d in METHODS.items():
    for _a in _d.get('aliases', []):
        METHOD_ALIASES[_a] = _m


def resolve_method(name):

    """Map a user method name or alias to its canonical method name.
    """

    key = name.strip().lower()
    if key in METHODS:
        return key
    if key in METHOD_ALIASES:
        return METHOD_ALIASES[key]
    raise KeyError(name)


def plan_steps(method_names):
    """Transitive closure of the requested methods' steps, in canonical
    (topological) order.  Returns (steps, why) where `why` maps every step
    to the chain of methods/steps that pulled it in."""
    needed, why = set(), {}

    def require(step, reason):
        if step in needed:
            return
        needed.add(step)
        why[step] = reason
        for dep in STEP_REQUIRES[step]:
            require(dep, f'{STEP_LABELS.get(step, step)} -> '
                         f'{STEP_LABELS.get(dep, dep)}')

    for m in method_names:
        for s in METHODS[m]['steps']:
            require(s, f'method "{m}"')
    return [s for s in STEP_ORDER if s in needed], why


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    'methods': DEFAULT_METHODS,
    'grid_spacing': 0.4,
    'auto_supercell': True,
    'max_supercell_cells': 8,        # rule-2b growth budget (0 = absolute 64)
    'kappa_mi': 2.4,                 # minimum-image validity margin (spec v2)
    'lcd_margin': 1.1,               # LCD iteration margin (spec v2 §2b)
    'seed': 0,
    'probes': {},                    # optional overrides, see example JSON
    'psd_cycles': 10000,
    'psd_bin_size': 0.25,
    'psd_max_pore': 20.0,
    'pore_network': {'wall_thickness': 1.0, 'safe_buffer': 6.0},
    'energy': {'rcut': 12.0, 'delta': 0.005, 'images': True,
               'access_threshold': 0.0},
    'hist': {'e_bounds': None, 'g_bounds': None},
    'output': {'save_grids': False, 'grid_format': 'npz',
               'save_xyz': False, 'xyz_suffix': '.energy.xyz',
               'compress': False,
               'summary_suffix': '.summary', 'grid_suffix': '.grid',
              'ehist_suffix': '_2dEH.npz', 'save_2deh': True},
}


def deep_merge(base, override):

    """Recursively merge ``override`` onto ``base`` into a new dict.
    """

    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path):

    """Load a JSON settings file merged onto DEFAULT_CONFIG; keys
        starting with '_' (documentation comments) are ignored.
    """

    with open(path) as fh:
        cfg = json.load(fh)
    cfg = {k: v for k, v in cfg.items() if not k.startswith('_')}
    return deep_merge(DEFAULT_CONFIG, cfg)


PROBE_KEYS = {                     # config name -> data dict key
    'helium_sigma': 'he_sigma', 'helium_epsilon': 'he_epsilon',
    'nitrogen_sigma': 'n_sigma', 'nitrogen_epsilon': 'n_epsilon',
    'ch4_sigma': 'probe_sigma', 'ch4_epsilon': 'probe_epsilon',
}


# ---------------------------------------------------------------------------
# Per-structure run
# ---------------------------------------------------------------------------

MAX_LCD_ROUNDS = 3                 # spec v2 §2b: replicate-and-rerun bound
MAX_LCD_CELLS = 64                 # absolute bound on the final replicate product
DEFAULT_SUPERCELL_CAP = 8          # default --max-supercell-cells for rule 2b


def _lcd_next_replicate(widths0, lcd, margin, current):

    """Next forced replication for the LCD validity check, or None to stop.

    The LCD is a cavity diameter read off a minimum-image distance field,
    so it is trustworthy only while every cell width covers it (the
    exactness radius is half a width; the requirement is therefore w_i >=
    margin * LCD on the FINAL cell, with w_i = width0_i * n_i). Returns the
    per-axis minimum multipliers from the base widths, never shrinking the
    current used replication (auto ∘ forced, passed as ``current``); None
    means satisfied - or the measured LCD is unusable (non-finite,
    non-positive), in which case the run's reported value stands and
    replicating blindly would serve nothing. Caller enforces MAX_LCD_CELLS
    and MAX_LCD_ROUNDS on the returned growth.
    """


    lcd, margin = float(lcd), float(margin)
    if not (math.isfinite(lcd) and math.isfinite(margin)) or lcd <= 0.0:
        return None
    try:
        need = tuple(max(int(math.ceil(margin * lcd / float(w) - 1e-12)), 1)
                     for w in widths0)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None                  # malformed widths: change nothing
    cur = tuple(current) if current else (1, 1, 1)
    nxt = tuple(max(n, c) for n, c in zip(need, cur))
    return None if nxt == cur else nxt


def _execute(cif_path, cfg, forced_replicate=None, verbose=False):

    """Prepare and run the auto-resolved pipeline once on one CIF file."""

    import torch
    from .utils import structure as util
    torch.manual_seed(cfg['seed'])

    t0 = time.perf_counter()
    data = util.prepare_input(str(cif_path), cfg['grid_spacing'],
                              auto_supercell=cfg.get('auto_supercell', True),
                              forced_replicate=forced_replicate,
                              kappa_mi=float(cfg.get('kappa_mi', 2.4)))

    # apply configurable knobs
    data['psd_cycles'] = torch.tensor([int(cfg['psd_cycles'])],
                                      dtype=torch.long, device='cuda')
    data['bin_size'] = float(cfg['psd_bin_size'])
    data['max_pore'] = torch.tensor([float(cfg['psd_max_pore'])],
                                    device='cuda')
    data['wall_thickness'] = torch.tensor(
        [float(cfg['pore_network']['wall_thickness'])], device='cuda')
    for cname, dkey in PROBE_KEYS.items():
        if cname in cfg['probes']:
            data[dkey] = torch.tensor([float(cfg['probes'][cname])],
                                      device='cuda')
    timings = {'prepare': (time.perf_counter() - t0) * 1e3}

    steps, why = plan_steps(cfg['methods'])
    for s in steps:
        torch.cuda.synchronize()
        t = time.perf_counter()
        if verbose:
            STEP_RUNNERS[s](data, cfg)
        else:
            with redirect_stdout(io.StringIO()):
                STEP_RUNNERS[s](data, cfg)
        torch.cuda.synchronize()
        timings[s] = (time.perf_counter() - t) * 1e3

    return data, steps, why, timings


def run_one(cif_path, cfg, verbose=False):

    """Run the auto-resolved pipeline on one CIF file.

        Rule 2a (cell validity before preparation) lives in prepare_input;
        here it is followed by rule 2b: if the computed LCD exceeds the
        cell's own minimum-image trust range, the cell is replicated and
        the pipeline rerun, bounded to MAX_LCD_ROUNDS rounds of growth and
        to ``max_supercell_cells`` total cells (default 8; 0 restores the
        absolute MAX_LCD_CELLS bound). Rule-2b growth of a few extra cells
        stays affordable anywhere, while a skewed big-pore cell demanding
        4x4x4 would multiply the lattice 64-fold and exhaust ordinary
        GPUs -- such growth is skipped by default and said so in the
        summary. ``--no-auto-supercell`` disables both rules.

        Returns (data, steps, why, timings): the populated pipeline dict,
        the executed step order, the per-step dependency explanation, and
        per-step wall times in seconds (the final pass). A run whose growth
        hit a cap carries
        ``data['lcd_supercell_warning']`` (shown in the summary) and its
        LCD is a lower bound at the size used.
    """

    cap = int(cfg.get('max_supercell_cells', DEFAULT_SUPERCELL_CAP))
    if cap <= 0:
        cap = MAX_LCD_CELLS
    forced = None
    for round_i in range(MAX_LCD_ROUNDS + 1):
        data, steps, why, timings = _execute(cif_path, cfg, forced,
                                             verbose=verbose)
        if not cfg.get('auto_supercell', True) or 'lcd' not in data:
            break
        nxt = _lcd_next_replicate(data['cell_widths0'], float(data['lcd']),
                                  float(cfg.get('lcd_margin', 1.1)),
                                  tuple(data['replicate']))
        if nxt is None:
            break                      # satisfied (or unusable LCD value)
        prod = nxt[0] * nxt[1] * nxt[2]
        if prod > MAX_LCD_CELLS:
            why_stop = f'exceeds the absolute bound ({MAX_LCD_CELLS} cells)'
        elif prod > cap:
            why_stop = (f'capped at {cap} cells (--max-supercell-cells; '
                        f'{prod} would be the valid size)')
        elif round_i == MAX_LCD_ROUNDS:
            why_stop = f'{MAX_LCD_ROUNDS} rounds'
        else:
            why_stop = None
        if why_stop is not None:
            held = tuple(int(n) for n in data['replicate'])
            data['lcd_supercell_warning'] = (
                f'LCD {float(data["lcd"]):.2f} A would need '
                f'{nxt[0]}x{nxt[1]}x{nxt[2]}; growth {why_stop}, analysis '
                f'runs at {held[0]}x{held[1]}x{held[2]} -- reported LCD '
                'is a lower bound and probe-volume figures are suspect '
                'at this size')
            break
        forced = nxt                   # totals; prepare composes by max
    if forced is not None and forced != tuple(data['auto_replicate']):
        data['lcd_supercell_replicate'] = tuple(forced)
    return data, steps, why, timings


# ---------------------------------------------------------------------------
# Summary formatting
# ---------------------------------------------------------------------------

def _cell_params(cell):
    import numpy as np
    c = cell.detach().cpu().numpy()
    a, b, cc = (np.linalg.norm(c[i]) for i in range(3))
    def ang(u, v):
        return math.degrees(math.acos(float(np.dot(u, v)
                                 / (np.linalg.norm(u) * np.linalg.norm(v)))))
    return a, b, cc, ang(c[1], c[2]), ang(c[0], c[2]), ang(c[0], c[1])


def _fmt_hist_edges(edges):

    """One-line bin-edge summary, e.g. '[-inf .. 0 .. +inf] w 2'."""


    import numpy as np
    e = np.asarray(edges, dtype=float)
    inner = e[np.isfinite(e)]
    left = '-inf' if np.isneginf(e[0]) else f'{e[0]:g}'
    right = '+inf' if np.isposinf(e[-1]) else f'{e[-1]:g}'
    step = (inner[1] - inner[0]) if inner.size > 1 else float('nan')
    out = (f'[{left} {inner[0]:g} .. {inner[-1]:g} {right}]'
           if np.isneginf(e[0]) else
           f'[{inner[0]:g} .. {inner[-1]:g} {right}]')
    return f'{out} w {step:g}'


def _fmt_flag(t):
    return 'yes' if t else 'no '


def format_summary(data, cif_path, cfg, requested, steps, timings):

    """Format the human-readable characterization report for one
        structure (also the content of NAME.summary).
    """

    L = []
    W = 68
    vol = float(data['volume'].item())
    mass = float(data['mass'].item())          # Da per cell
    dens = float(data['density'].item())
    a, b, c, al, be, ga = _cell_params(data['cell'])
    grid_pts = int(data['grid'].shape[0])
    m3g = mass * 1.660539                      # Da -> g scale factor

    def grav(v_a3):
        return v_a3 / m3g                      # cm^3/g

    L.append('=' * W)
    L.append(f' GPoreU characterization summary - {cif_path.name}')
    L.append('=' * W)
    L.append(f'  atoms            : {int(data["coord"].shape[0])}')
    L.append(f'  cell             : a={a:.3f}  b={b:.3f}  c={c:.3f}  '
             f'alpha={al:.2f} beta={be:.2f} gamma={ga:.2f}')
    L.append(f'  cell volume      : {vol:.1f} A^3     '
             f'density: {dens:.3f} g/cm^3')
    auto = tuple(int(n) for n in data.get('auto_replicate',
                                          data.get('replicate', (1, 1, 1))))
    if auto != (1, 1, 1):
        widths = data['supercell_widths']
        L.append(f'  auto-supercell   : {auto[0]}x{auto[1]}x{auto[2]} '
                 f'(min width {float(min(widths)):.2f} < threshold T '
                 f'{float(data["supercell_tau"]):.2f} A)')
    lcd_rep = tuple(int(n) for n in data.get('lcd_supercell_replicate',
                                             (1, 1, 1)))
    if lcd_rep != (1, 1, 1) and lcd_rep != auto and 'lcd' in data:
        edge = float(cfg.get('lcd_margin', 1.1)) * float(data['lcd'])
        L.append(f'  lcd-supercell    : {lcd_rep[0]}x{lcd_rep[1]}x'
                 f'{lcd_rep[2]} (LCD {float(data["lcd"]):.2f} A needs '
                 f'widths >= {edge:.1f} A)')
    if data.get('lcd_supercell_warning'):
        L.append(f'  lcd-supercell warning : {data["lcd_supercell_warning"]}')
    L.append(f'  grid             : {int(data["nx"])} x {int(data["ny"])} x '
             f'{int(data["nz"])} @ {cfg["grid_spacing"]:.3f} A '
             f'({grid_pts} points)')
    L.append('-' * W)

    req = set(requested)

    if 'porosity' in req:
        vh = float(data['access_he_pore_volume'])
        vg = float(data['access_geo_pore_volume'])
        L.append(f'  pore volume (He, probe {float(data["he_sigma"]):.2f} A)'
                 f' : {vh:10.2f} A^3   {grav(vh):6.3f} cm^3/g')
        L.append(f'  pore volume (geometric)              '
                 f' : {vg:10.2f} A^3   {grav(vg):6.3f} cm^3/g')

    if 'percolation' in req:
        def flags(p):
            return (f'[{_fmt_flag(data[p + "_x"])},'
                    f'{_fmt_flag(data[p + "_y"])},'
                    f'{_fmt_flag(data[p + "_z"])}]  (x,y,z)')
        L.append(f'  percolates He        : {flags("he_perc")}')
        L.append(f'  percolates N2        : {flags("n_perc")}')
        L.append(f'  percolates geometric : {flags("geo_perc")}')

    if 'ffv' in req:
        ffv = float(data['ffv'].item()) if hasattr(data['ffv'], 'item') \
            else float(data['ffv'])
        pov = data['probe_occupiable_volume']
        pov = float(pov.item()) if hasattr(pov, 'item') else float(pov)
        L.append(f'  FFV (N2 probe)       : {ffv:10.4f}     occupiable '
                 f'{pov:.1f} A^3 ({grav(pov):.3f} cm^3/g)')

    if 'pore_size_distribution' in req:
        pmax = float(data['pore_out'].max().item())
        L.append(f'  PSD: max sampled pore diameter {pmax:.2f} A '
                 f'(bins {cfg["psd_bin_size"]} A to {cfg["psd_max_pore"]} A, '
                 f'{cfg["psd_cycles"]} cycles)')

    if 'surface_area' in req:
        sa = float(data['total_surface_area'].item())
        L.append(f'  surface area       : {sa:10.1f} A^2/cell   '
                 f'{sa / m3g * 1e4:8.2f} m^2/g')

    # PoreBlazer-style network-accessible block: every quantity summed
    # only over points whose lattice node lies on the N2-probe network
    # (the percolating clusters of the N2-accessible region).  Available
    # whenever the connectivity step ran alongside the source methods.
    if 'connectivity' in steps and 'net_v_po' in data:
        vpo = float(data['net_v_po'])
        vg = float(data['net_v_g'])
        vh = float(data['net_v_he'])
        L.append('  network (N2 probe) :')
        L.append(f'     V_PO  N2-occupiable : {vpo:10.2f} A^3   '
                 f'{grav(vpo):6.3f} cm^3/g   '
                 f'FV_PO {float(data["net_fv_po"]):.4f}')
        L.append(f'     V_G   geometric     : {vg:10.2f} A^3   '
                 f'{grav(vg):6.3f} cm^3/g')
        L.append(f'     V_He                : {vh:10.2f} A^3   '
                 f'{grav(vh):6.3f} cm^3/g')
        if 'network_surface_area' in data:
            san = float(data['network_surface_area'].item())
            L.append(f'     S_AC                : {san:10.1f} A^2/cell   '
                     f'{san / m3g * 1e4:8.2f} m^2/g')

    if 'pore_network' in req:
        npores = int(data['num_pores'])
        rmax = (float(data['maxima_radii'].max().item())
                if 'maxima_radii' in data and data['maxima_radii'].numel()
                else float('nan'))
        L.append(f'  pore network       : {npores} pore(s); largest pore '
                 f'radius ~{rmax:.2f} A')
        before = (int(data['centers_before_pbc'].numel())
                  if 'centers_before_pbc' in data else npores)
        L.append(f'     floods {int(data["flood_iterations"])} sweeps; '
                 f'{before} pore(s) before PBC -> {npores} after periodic '
                 f'grouping')

    if 'pld' in req or 'lcd' in req:
        if 'pld' in data:
            L.append(f'  PLD                : {float(data["pld"]):10.3f} A '
                     f'(dimension D{int(data["pld_dimension"])})')
            L.append(f'     per axis: X {float(data["pld_x"]):.3f}   '
                     f'Y {float(data["pld_y"]):.3f}   '
                     f'Z {float(data["pld_z"]):.3f} A')
        if 'lcd' in data:
            L.append(f'  LCD                : {float(data["lcd"]):10.3f} A')

    if 'energy_grid' in req and 'energies' in data:
        acc = ~data['geo_grid_occ']
        e = data['energies'][acc]
        if e.numel():
            L.append(f'  CH4 energy grid    : accessible min '
                     f'{float(e.min()):.2f} / mean {float(e.mean()):.2f} / '
                     f'max {float(e.max()):.2f} kJ/mol '
                     f'(rcut {cfg["energy"]["rcut"]} A)')

    if 'energy_histogram' in req and 'energy_histogram' in data:
        h = data['energy_histogram']
        hf = data['energy_histogram_fraction']
        L.append(f'  CH4 2D histogram   : {int(h.sum().item())} grid points '
                 f'-> {tuple(h.shape)} (E x |grad E|); '
                 f'E {_fmt_hist_edges(data["energy_histogram_e_edges"])}, '
                 f'|G| {_fmt_hist_edges(data["energy_histogram_g_edges"])}; '
                 f'volume fractions sum {float(hf.sum().item()):.6f}')

    if ('access_energy_histogram' in req
            and 'access_energy_histogram' in data):
        h = data['access_energy_histogram']
        hf = data['access_energy_histogram_fraction']
        n_acc = int(data['access_energy_accessible_points'])
        n_tot = data['energies'].numel()
        thr = float(cfg['energy'].get('access_threshold', 0.0))
        frac = n_acc / n_tot if n_tot else 0.0
        L.append(f'  access CH4 2D hist   : accessible {n_acc}/{n_tot} '
                 f'points ({frac * 100:.1f}%, E < {thr:.2f} kJ/mol) -> '
                 f'{tuple(h.shape)} bins; volume fractions over ALL grid '
                 f'points (sum = accessible fraction) '
                 f'{float(hf.sum().item()):.6f}')

    L.append('-' * W)
    order = ' -> '.join(steps)
    L.append(f'  pipeline (auto-resolved): {order}')
    tline = '  ' + '  '.join(f'{k}={v:.1f}ms' for k, v in timings.items()
                             if v >= 0.05)
    L.append(f' timings:{tline[1:]}')
    L.append('=' * W)
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# Grid property dump
# ---------------------------------------------------------------------------

GRID_DUMP_KEYS = {               # file key -> data key
    'points': 'grid',
    'occ_geo': 'geo_grid_occ',
    'occ_helium': 'he_grid_occ',
    'occ_nitrogen': 'n_grid_occ',
    'free_radius': 'grid_radaii',
    'lj_helium_K': 'he_lj_energy',
    'lj_nitrogen_K': 'n_lj_energy',
    'access_geo': 'geo_access',
    'access_helium': 'he_access',
    'access_nitrogen': 'n_access',
    'pore_out': 'pore_out',
    'pore_labels': 'pore_labels',
    'safe_mask': 'safe_mask',
    'ch4_energy_kJ_mol': 'energies',
    'ch4_gradient_kJ_mol_A': 'gradients',
    'energy_histogram_counts': 'energy_histogram',
    'energy_histogram_fraction': 'energy_histogram_fraction',
    'energy_histogram_e_edges': 'energy_histogram_e_edges',
    'energy_histogram_g_edges': 'energy_histogram_g_edges',
    'access_energy_histogram_counts': 'access_energy_histogram',
    'access_energy_histogram_fraction': 'access_energy_histogram_fraction',
    'access_energy_histogram_e_edges': 'access_energy_histogram_e_edges',
    'access_energy_histogram_g_edges': 'access_energy_histogram_g_edges',
}


def save_grid(data, grid_path, cfg):

    """Write the grid property arrays of one structure to FILE
        (numpy npz format, or torch pt with grid_format='pt').
    """

    import torch
    fmt = cfg['output']['grid_format']
    payload = {k: data[v].detach().cpu()
               for k, v in GRID_DUMP_KEYS.items() if v in data}
    payload['grid_shape'] = torch.tensor(
        [int(data['nx']), int(data['ny']), int(data['nz'])])
    if fmt == 'pt':
        torch.save(dict(payload), grid_path)
        return
    import numpy as np
    savef = np.savez_compressed if cfg['output']['compress'] else np.savez
    arrays = {k: (v.numpy() if hasattr(v, 'numpy') else v)
              for k, v in payload.items()}
    # open handle: np.savez would otherwise append '.npz' to the path
    with open(grid_path, 'wb') as fh:
        savef(fh, **arrays)


def save_2deh(data, npz_path):

    """Export the 2D histograms to NAME_2dEH.npz (compressed npz).

    For every histogram that was computed, the file carries quartets

        <name>, <name>_counts, <name>_e_edges, <name>_g_edges

    with <name> in {energy_histogram, access_energy_histogram}. The bare
    <name> array is the fraction of UNIT-CELL volume per bin (outer bins
    on both axes are open, so the sums are exact: 1.0 over all bins for
    energy_histogram, the accessible fraction for the access variant);
    <name>_counts are grid points and the edge arrays carry +-inf at the
    open ends. Returns False (writes nothing) when no histogram ran.
    """

    import numpy as np

    def _np(x):
        return np.asarray(x.float().cpu().numpy() if hasattr(x, 'cpu') else x)

    out = {}
    for name in ('energy_histogram', 'access_energy_histogram'):
        if name not in data:
            continue
        out[name] = _np(data[name + '_fraction'])
        out[name + '_counts'] = _np(data[name]).astype(np.int64)
        out[name + '_e_edges'] = _np(data[name + '_e_edges'])
        out[name + '_g_edges'] = _np(data[name + '_g_edges'])
    if not out:
        return False
    np.savez_compressed(npz_path, **out)
    return True


def save_energy_xyz(data, xyz_path):

    """Write the CH4 energy / gradient grid as extended XYZ.

        One line per grid point:  X  x y z  E  |grad E|
        (Angstrom, kJ/mol, kJ mol^-1 A^-1).  The dummy element 'X' marks
        non-atomic sample points; the two trailing data columns are read
        as occupancy / beta-factor by VMD and as named extended-XYZ
        columns by OVITO and most grid viewers.
    """

    import numpy as np

    pts = data['grid'].detach().cpu().numpy()
    energy = data['energies'].detach().cpu().numpy()
    grad = data['gradients'].detach().cpu().numpy()
    n = pts.shape[0]
    header = (f'GPoreU CH4 energy grid: {n} points; '
              f'columns: energy_kJ_mol grad_energy_kJ_mol_A')
    symbols = 'X'
    table = np.column_stack([pts, energy, grad]).astype(np.float64)
    buf = io.StringIO()
    np.savetxt(buf, table, fmt='%.4f %.4f %.4f %.6g %.6g')
    with open(xyz_path, 'w') as fh:
        fh.write(f'{n}\n{header}\n')
        fh.writelines(f'{symbols} {line}\n'
                      for line in buf.getvalue().splitlines())


# ---------------------------------------------------------------------------
# Input expansion / main
# ---------------------------------------------------------------------------

def expand_inputs(paths):

    """Expand CLI inputs (CIF files and/or directories) into a sorted
        list of existing CIF paths, skipping broken symlinks.
    """

    cif_files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            # one scandir pass with cached DirEntry type checks; an "f in
            # uniq" membership test over lists of paths is O(n^2) and cost
            # ~25 s for a 20k-file directory.
            found = []
            try:
                entries = list(os.scandir(p))
            except OSError as exc:
                raise FileNotFoundError(f'input not found: {p}') from exc
            for e in entries:
                if not e.name.lower().endswith('.cif'):
                    continue
                try:
                    if e.is_file():   # follows symlinks; broken link -> False
                        found.append(p / e.name)
                except OSError:
                    pass
            found.sort(key=lambda q: q.name)
            if not found:
                print(f'warning: no .cif files found in {p}',
                      file=sys.stderr)
            cif_files.extend(found)
        elif p.is_file():
            cif_files.append(p)
        else:
            raise FileNotFoundError(f'input not found: {p}')
    # stable, de-duplicated order
    out, seen = [], set()
    for f in cif_files:
        r = os.path.realpath(f)
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def list_methods():

    """Print the method table with aliases and resolved step
        dependencies.
    """

    print('GPoreU methods (name = steps required):')
    for m in METHODS:
        steps, _ = plan_steps([m])
        alias = ', '.join(METHODS[m].get('aliases', []))
        print(f'  {m:<24}{"[alias: " + alias + "]" if alias else "":<26}'
              f'{METHODS[m]["help"]}')
        if len(steps) > len(METHODS[m]['steps']):
            extra = [s for s in steps if s not in METHODS[m]['steps']]
            print(f'  {"":<24}{"":<26}'
                  f'(auto-requests: {", ".join(extra)})')
    print('\ndefault set: ' + ', '.join(DEFAULT_METHODS))
    print('\nsteps and dependencies:')
    for s in STEP_ORDER:
        deps = ', '.join(STEP_REQUIRES[s]) or '-'
        print(f'  {s:<14} {STEP_LABELS[s]:<38} requires: {deps}')


def main(argv=None):

    """Command-line entry point; returns the process exit code
        (0 success, 1 any structure failed, 2 no CUDA GPU).
    """

    ap = argparse.ArgumentParser(
        prog='gporeu',
        usage='gporeu [inputs ...] [options]',
        description='GPoreU pore characterization for one CIF file or a '
                    'directory of CIF files. Full characterization runs by '
                    'default; -m selects a subset (dependencies are added '
                    'automatically). See --list-methods and --init-config.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='examples:\n'
               '  gporeu IRMOF1.cif                       full default set\n'
               '  gporeu ./cifs/ -o out/ --save-grids     batch + NAME.grid\n'
               '  gporeu ./cifs/ -m pld,porosity -c settings.json\n'
               '  gporeu MOF.cif -m ehist,acchist --save-grids \\\n'
               '         --hist-ebins=-20:0:2 --hist-gbins=0:120:15\n'
               '                                          custom CH4 histogram bins\n'
               '  gporeu MOF.cif --explain                resolved plan only\n'
               '  gporeu --list-methods                   methods + dependencies\n'
               '  gporeu --init-config my.json            settings template\n'
               '\n'
               'The 2D CH4 histogram is exported to NAME.grid as fractional cell\n'
               'volume: energy_histogram_fraction sums to 1.0 (open outer bins\n'
               'count every grid point).  Worked example:\n'
               'docs/examples/energy_histogram_bounds.md\n')
    ap.add_argument('inputs', nargs='*', metavar='inputs',
                    help='CIF file(s) and/or directories containing CIF files')

    g = ap.add_argument_group('analysis')
    g.add_argument('-m', '--methods', default=None,
                   metavar='LIST',
                   help='comma-separated method list, e.g. porosity,pld,ehist '
                        '(aliases accepted; overrides config; '
                        'see --list-methods)')
    g.add_argument('--explain', action='store_true',
                   help='print the dependency-resolved execution plan and exit')

    g = ap.add_argument_group('grid and cell validity')
    g.add_argument('-g', '--grid-spacing', type=float, default=None,
                   metavar='A',
                   help='probe-grid spacing in Angstrom (overrides config; '
                        'default 0.4)')
    g.add_argument('-s', '--seed', type=int, default=None,
                   help='RNG seed for probe sampling (overrides config; '
                        'default 0)')
    g.add_argument('--no-auto-supercell', dest='auto_supercell',
                   action='store_false', default=None,
                   help='keep the input cell exactly as given: skip the '
                        'cell-validity supercell rules 2a/2b (see README)')
    g.add_argument('--max-supercell-cells', dest='max_supercell_cells',
                   type=int, default=None, metavar='N',
                   help='budget for LCD-driven (rule 2b) cell growth: never '
                        'analyse more than N cells (default 8). A skewed '
                        'large-pore cell may demand e.g. 4x4x4=64 cells; '
                        'growth beyond the budget is skipped with a warning '
                        'and the LCD is then a lower bound. 0 lifts the '
                        'budget to the absolute bound (64)')

    g = ap.add_argument_group('2D CH4 energy histogram')
    g.add_argument('--hist-ebins', dest='hist_ebounds', default=None,
                   metavar='MIN:MAX:STEP',
                   help='energy-axis bin edges in kJ/mol, e.g. -24:0:2; the '
                        'outermost bins stay open so the exported volume '
                        'fractions always sum to 1 (default reference '
                        '-24:0:2; overrides settings hist.e_bounds). A '
                        'leading minus needs the equals form: '
                        '--hist-ebins=-24:0:2')
    g.add_argument('--hist-gbins', dest='hist_gbins', default=None,
                   metavar='MIN:MAX:STEP',
                   help='|gradient|-axis bin edges in kJ mol^-1 A^-1, e.g. '
                        '0:112:28 (default reference 0:112:28; overrides '
                        'settings hist.g_bounds)')

    g = ap.add_argument_group('output')
    g.add_argument('-o', '--outdir', default=None,
                   help='output directory (default: ./gporeu_results)')
    g.add_argument('--save-grids', action='store_true',
                   help='also write NAME.grid: grid property arrays, incl. '
                        'histogram counts/fractions/edges when computed')
    g.add_argument('--save-xyz', action='store_true',
                   help='also write NAME.energy.xyz: per-grid-point CH4 '
                        'energy and |gradient| as extended XYZ (requires '
                        'the energy_grid method)')
    g.add_argument('--no-2deh', dest='save_2deh', action='store_false',
                   default=None,
                   help='skip the NAME_2dEH.npz histogram dump; by default '
                        'every energy_histogram / access_energy_histogram '
                        'run writes both histograms, raw counts and bin '
                        'edges next to the summaries')
    g.add_argument('--grid-format', choices=['npz', 'pt'], default=None,
                   help='NAME.grid container format (default npz)')

    g = ap.add_argument_group('configuration and diagnostics')
    g.add_argument('-c', '--config', default=None, metavar='FILE',
                   help='JSON settings file (gporeu --init-config writes '
                        'a documented template)')
    g.add_argument('--init-config', metavar='FILE', default=None,
                   help='write the documented settings template to FILE '
                        'and exit')
    g.add_argument('--list-methods', action='store_true',
                   help='list selectable methods and their dependencies '
                        'and exit')
    g.add_argument('-v', '--verbose', action='store_true',
                   help='show stage diagnostics (prints, profiler off)')
    g.add_argument('-q', '--quiet', action='store_true',
                   help='suppress stdout summaries and progress (files are '
                        'still written; failures report one stderr line)')
    args = ap.parse_args(argv)

    if args.list_methods:
        list_methods()
        return 0
    if args.init_config:
        import shutil
        tpl = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'settings.example.json')
        shutil.copyfile(tpl, args.init_config)
        print(f'example settings written to {args.init_config}')
        return 0
    if not args.inputs:
        ap.error('no input given (a CIF file or a directory of them)')

    import copy
    cfg = (load_config(args.config) if args.config
           else copy.deepcopy(DEFAULT_CONFIG))
    if args.methods:
        try:
            cfg['methods'] = [resolve_method(m) for m in
                              args.methods.split(',')]
        except KeyError as e:
            ap.error(f'unknown method: {e} (see --list-methods)')
    else:
        cfg['methods'] = [resolve_method(m) for m in cfg['methods']]
    if args.grid_spacing is not None:
        cfg['grid_spacing'] = args.grid_spacing
    if args.seed is not None:
        cfg['seed'] = args.seed
    for _flag, _key in ((args.hist_ebounds, 'e_bounds'),
                        (args.hist_gbins, 'g_bounds')):
        if _flag is not None:
            try:
                _parsed = _parse_hist_triple(_flag)
            except ValueError as e:
                ap.error(str(e))
            if not isinstance(cfg.get('hist'), dict):
                cfg['hist'] = {}
            cfg['hist'][_key] = _parsed
    if args.auto_supercell is False:
        cfg['auto_supercell'] = False
    if args.max_supercell_cells is not None:
        cfg['max_supercell_cells'] = max(0, int(args.max_supercell_cells))
    if args.save_grids:
        cfg['output']['save_grids'] = True
    if args.save_xyz:
        cfg['output']['save_xyz'] = True
    if args.save_2deh is not None:
        cfg['output']['save_2deh'] = args.save_2deh
    if args.grid_format:
        cfg['output']['grid_format'] = args.grid_format

    files = expand_inputs(args.inputs)
    if not files:
        ap.error('nothing to run on')

    if args.explain:
        steps, why = plan_steps(cfg['methods'])
        print('requested methods : ' + ', '.join(cfg['methods']))
        print('execution plan    : ' + ' -> '.join(steps))
        for s in steps:
            print(f'   {s:<14} <- {why[s]}')
        return 0

    import torch
    if not torch.cuda.is_available():
        print('error: GPoreU requires a CUDA GPU', file=sys.stderr)
        return 2

    outdir = Path(args.outdir) if args.outdir else Path('gporeu_results')
    outdir.mkdir(parents=True, exist_ok=True)

    failures = 0
    done_files = []
    for i, cif in enumerate(files, 1):
        tag = f'[{i}/{len(files)}] {cif.name}'
        data = None
        try:
            data, steps, why, timings = run_one(cif, cfg,
                                                verbose=args.verbose and
                                                not args.quiet)
            text = format_summary(data, cif, cfg, cfg['methods'], steps,
                                  timings)
            if not args.quiet:
                print(f'--- {tag} ' + '-' * max(0, 60 - len(tag)))
                print(text, flush=True)
            summary_path = outdir / (cif.stem + cfg['output']['summary_suffix'])
            summary_path.write_text(text + '\n')
            done_files.append(summary_path)
            if cfg['output']['save_grids']:
                grid_path = outdir / (cif.stem + cfg['output']['grid_suffix'])
                save_grid(data, grid_path, cfg)
                if not args.quiet:
                    print(f'  grid properties ->  {grid_path}')
                done_files.append(grid_path)
            if cfg['output']['save_xyz']:
                if 'energies' in data:
                    xyz_path = outdir / (cif.stem
                                         + cfg['output']['xyz_suffix'])
                    save_energy_xyz(data, xyz_path)
                    if not args.quiet:
                        print(f'  energy grid xyz ->  {xyz_path}')
                    done_files.append(xyz_path)
                else:
                    print('  energy grid xyz: skipped '
                          '(energy_grid method not run)', file=sys.stderr)
            if cfg['output'].get('save_2deh', True):
                npz_path = outdir / (cif.stem + cfg['output']['ehist_suffix'])
                if save_2deh(data, npz_path):
                    if not args.quiet:
                        print(f'  2d histograms   ->  {npz_path}')
                    done_files.append(npz_path)
        except Exception as exc:                    # batch resilience
            failures += 1
            # one informative line survives --quiet: a silent batch must
            # never hide WHICH structures failed (the summary files on
            # disk carry the same message, stderr is the live view).
            print(f'{tag}  FAILED: {type(exc).__name__}: {exc}',
                  file=sys.stderr)
            if not args.quiet:
                import traceback
                traceback.print_exc()
            err_path = outdir / (cif.stem + cfg['output']['summary_suffix'])
            err_path.write_text(f'{cif.name}: ERROR {type(exc).__name__} '
                                f'{exc}\n')
        finally:
            data = None
            torch.cuda.empty_cache()

    if len(files) > 1 and not args.quiet:
        print(f'\nprocessed {len(files) - failures}/{len(files)} structures '
              f'-> {outdir.resolve()}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
