"""Configurable 2D energy-histogram bounds + fractional-volume units.

Spec: docs/superpowers/specs/2026-12-04-hist-bounds-design.md.
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)

from gporeu.energy import (build_2d_energy_histogram,  # noqa: E402
                           build_2d_energy_histogram_access, hist_bins)

INF = float('inf')


def _field(n=200_000, seed=7):
    rng = np.random.default_rng(seed)
    e = rng.uniform(-40.0, 10.0, n)
    g = np.abs(rng.normal(0.0, 40.0, n))
    return (e, g, torch.tensor(e, device='cuda', dtype=torch.float32),
            torch.tensor(g, device='cuda', dtype=torch.float32))


def _ref_v11(e, g):
    """The v1.1 reference binning, verbatim from histogram_2d_kernel."""
    eb = np.floor((e + 24.0) / 2.0).astype(np.int64) + 1
    eb = np.where(e < -24.0, 0, np.where(e >= 0.0, 13, eb))
    gb = np.floor(g / 28.0).astype(np.int64)
    gb = np.where(g >= 112.0, 4, gb)
    h = np.zeros((5, 14), dtype=np.int64)
    np.add.at(h, (gb, eb), 1)
    return h


def test_reference_defaults_reproduced():
    e, g, E, G = _field()
    counts, frac, e_edges, g_edges = build_2d_energy_histogram(E, G)
    assert tuple(counts.shape) == (5, 14)
    assert torch.equal(counts.cpu().to(torch.int64),
                       torch.from_numpy(_ref_v11(e, g)))
    assert float(frac.sum()) == pytest.approx(1.0, abs=1e-5)
    assert np.isneginf(e_edges[0]) and np.isposinf(e_edges[-1])
    assert np.allclose(np.asarray(e_edges)[1:-1],
                       np.arange(-24.0, 0.0001, 2.0))
    assert np.allclose(np.asarray(g_edges),
                       [0.0, 28.0, 56.0, 84.0, 112.0, INF])


def test_custom_bounds_open_ends_sum_to_one():
    e, g, E, G = _field()
    counts, frac, e_edges, g_edges = build_2d_energy_histogram(
        E, G, e_bounds=(-10.0, 0.0, 2.5), g_bounds=(0.0, 45.0, 15.0))
    # 4 internal energy intervals + open under + open over = 6 columns;
    # gradient 3 intervals, start 0 (no open under row) + open over = 4.
    assert tuple(counts.shape) == (4, 6)
    assert int(counts.sum()) == e.size
    assert float(frac.sum()) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(np.asarray(e_edges),
                       [-INF, -10.0, -7.5, -5.0, -2.5, 0.0, INF])
    assert np.allclose(np.asarray(g_edges), [0.0, 15.0, 30.0, 45.0, INF])


def test_hand_placed_points_land_in_open_edge_bins():
    e = np.array([-11.0, -12.0, -8.0, 0.5, 3.0])
    g = np.array([1.0, 50.0, 44.99, 20.0, 46.0])
    E = torch.tensor(e, device='cuda')
    G = torch.tensor(g, device='cuda')
    counts, _, _, _ = build_2d_energy_histogram(
        E, G, e_bounds=(-10.0, 0.0, 2.5), g_bounds=(0.0, 45.0, 15.0))
    c = counts.cpu().numpy()
    assert c[0, 0] == 1          # E=-11 (<-10 open under) at |grad|=1
    assert c[3, 0] == 1          # E=-12 open under, |grad|=50 open over
    assert c[2, 1] == 1          # E=-8 first internal column, grad 44.99
    assert c[1, 5] == 1          # E=0.5 open over column, grad 20
    assert c[3, 5] == 1          # E=3 open over, grad 46 open over
    assert c.sum() == len(e)


def test_hist_bins_validation():
    for bad in ((0.0, 10.0, -1.0), (10.0, 0.0, 1.0), (0.0, 10.0, 3.0),
                (float('nan'), 1.0, 0.5), (0.0, 1.0, float('nan'))):
        with pytest.raises(ValueError):
            hist_bins(bad)
    ok = hist_bins((-24.0, 0.0, 2.0))
    assert ok['start'] == -24.0 and ok['step'] == 2.0
    assert ok['n_intervals'] == 12


def test_access_variant_custom_bounds(monkeypatch):
    # Small periodic cell, synthetic energies: accessible fraction export.
    # Build the energy field directly; reuse the access builder.
    n = 64
    e = np.full((4, 4, 4), 5.0)
    e[:2, :, :] = -5.0                     # 32 points accessible
    e[0, 0, 0] = -30.0                     # one of those 32, deeper
    energies = torch.tensor(e, device='cuda', dtype=torch.float32)
    cell = torch.eye(3, device='cuda') * 10.0
    counts, frac, n_acc, e_edges, g_edges = build_2d_energy_histogram_access(
        energies, 4, 4, 4, cell, 1.0,
        e_bounds=(-10.0, 0.0, 2.5), g_bounds=(0.0, 3.0, 1.0))
    assert n_acc == 32
    assert int(counts.sum()) == 32
    # Fraction denominator is the FULL grid: sum == accessible fraction.
    assert float(frac.sum()) == pytest.approx(32 / 64, abs=1e-6)
    # The -30 point sits in the open under column; the -5 points in the
    # open over column of the energy axis (>= 0? no: -5 is internal).
    col_e_30 = 0
    col_e_m5 = int(np.floor((-5.0 + 10.0) / 2.5)) + 1
    assert n_acc == int(counts[:, col_e_30].sum()) + \
        int(counts[:, col_e_m5].sum())


# ---------------------------------------------------------------------------
# CLI: flags, settings precedence, npz export, summary (Task 2).
# ---------------------------------------------------------------------------

import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

from gporeu.cli import (DEFAULT_CONFIG, _parse_hist_triple,  # noqa: E402
                        main, run_one)

_CIF_DIR = os.environ.get('GPOREU_TEST_CIF_DIR')
_WEI = os.path.join(_CIF_DIR or '', 'WEI.cif')


def test_parse_hist_triple():
    assert _parse_hist_triple('-24:0:2') == (-24.0, 0.0, 2.0)
    assert _parse_hist_triple('0 : 100 : 25') == (0.0, 100.0, 25.0)
    assert _parse_hist_triple(None) is None
    assert _parse_hist_triple('default') is None
    for bad in ('a:b', '0:10:0', '0:10:3', '5:1:1'):
        with pytest.raises((ValueError, SystemExit)):
            _parse_hist_triple(bad)


def test_default_config_has_hist_section():
    hb = DEFAULT_CONFIG['hist']
    assert hb['e_bounds'] is None and hb['g_bounds'] is None


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_cli_custom_bounds_export_fractional(tmp_path):
    rc = main([_WEI, '-m', 'ehist,acchist', '--grid-spacing', '0.8',
               '--hist-ebins=-20:0:4', '--hist-gbins=0:100:25',
               '--save-grids', '-o', str(tmp_path)])
    assert rc == 0
    summary = (tmp_path / 'WEI.summary').read_text()
    assert 'CH4 2D histogram' in summary          # v1.1 prefix preserved
    assert '-20' in summary and '+inf' in summary
    g = np.load(tmp_path / 'WEI.grid')
    frac = g['energy_histogram_fraction']
    counts = g['energy_histogram_counts']
    ngrid = counts.sum()
    assert abs(frac.sum() - 1.0) < 1e-4           # fractional VOLUME, sums to 1
    ee = np.asarray(g['energy_histogram_e_edges'])
    assert np.isneginf(ee[0]) and np.isposinf(ee[-1])
    assert ee[1] == -20.0 and ee[-2] == 0.0
    assert g['access_energy_histogram_counts'].sum() <= ngrid
    assert np.allclose(np.asarray(g['access_energy_histogram_fraction']),
                       g['access_energy_histogram_counts'] / ngrid,
                       atol=1e-6)


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_cli_flag_beats_settings_json(tmp_path):
    cfgp = tmp_path / 'h.json'
    cfgp.write_text(json.dumps(
        {'grid_spacing': 0.8, 'methods': ['ehist'],
         'output': {'save_grids': True},
         'hist': {'e_bounds': [-30.0, 0.0, 3.0],
                  'g_bounds': [0.0, 200.0, 50.0]}}))
    out = tmp_path / 'o'
    assert main(['-c', str(cfgp), _WEI, '--hist-ebins=-12:0:3',
                 '-o', str(out)]) == 0
    g = np.load(out / 'WEI.grid')
    ee = np.asarray(g['energy_histogram_e_edges'])
    assert ee[1] == -12.0           # CLI overrode the JSON
    ge = np.asarray(g['energy_histogram_g_edges'])
    assert ge[1] == 50.0            # untouched axis keeps the JSON value


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_run_one_cfg_path_custom_bounds(tmp_path):
    # Dict-driven run_one (programmatic) reaches the builders too.
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['energy_histogram']
    cfg['grid_spacing'] = 0.8
    cfg['hist'] = {'e_bounds': [-16.0, 0.0, 4.0], 'g_bounds': None}
    cfg['output']['outdir'] = str(tmp_path)
    data, *_ = run_one(_WEI, cfg)
    assert data['energy_histogram'].shape[1] == 4 + 2   # 4 internal + 2 open
    assert abs(float(data['energy_histogram_fraction'].sum()) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Review follow-ups (v1.2.1): bin-count cap, settings-JSON 'default'
# strings, gradient start>0 open under-row, and the doc column convention.
# ---------------------------------------------------------------------------

def test_hist_bins_caps_excessive_bin_count():
    ok = hist_bins((0.0, 100.0, 1e-3))          # exactly 100_000 intervals
    assert ok['n_intervals'] == 100_000
    with pytest.raises(ValueError, match='bin'):
        hist_bins((0.0, 100.0, 5e-4))           # 200_000 intervals > cap
    with pytest.raises(ValueError, match='bin'):
        hist_bins((0.0, 10.0, 1e-300))          # overflow attempt
    with pytest.raises(ValueError, match='bin'):
        hist_bins((0.0, 1e9, 1e-6))             # 1e15 intervals


def test_gradient_start_above_zero_opens_under_row():
    e = np.full(3, -5.0)
    g = np.array([5.0, 25.0, 105.0])            # under, [10,30), [90,110)
    E = torch.tensor(e, device='cuda')
    G = torch.tensor(g, device='cuda')
    counts, frac, ee, ge = build_2d_energy_histogram(
        E, G, e_bounds=(-10.0, 0.0, 5.0), g_bounds=(10.0, 110.0, 20.0))
    assert tuple(counts.shape) == (7, 4)        # 5 internal G rows + 2 open
    assert np.isneginf(ge[0]) and ge[1] == 10.0
    col = 2                                     # -5 kJ/mol -> [-5, 0)
    assert counts[0, col] == 1 and counts[1, col] == 1
    assert counts[5, col] == 1                  # 105 -> [90, 110)
    assert int(counts.sum()) == 3


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_settings_json_default_strings_map_to_reference(tmp_path):
    cfgp = tmp_path / 'h2.json'
    cfgp.write_text(json.dumps(
        {'grid_spacing': 0.8, 'methods': ['ehist'],
         'output': {'save_grids': True},
         'hist': {'e_bounds': 'default', 'g_bounds': ''}}))
    out = tmp_path / 'o2'
    assert main(['-c', str(cfgp), _WEI, '-o', str(out)]) == 0
    ee = np.asarray(np.load(out / 'WEI.grid')['energy_histogram_e_edges'])
    assert ee[1] == -24.0 and ee[-2] == 0.0     # reference bounds restored


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_settings_json_junk_string_fails_clearly(tmp_path, capsys):
    cfgp = tmp_path / 'h3.json'
    cfgp.write_text(json.dumps(
        {'grid_spacing': 0.8, 'methods': ['ehist'],
         'hist': {'e_bounds': 'banana'}}))
    assert main(['-c', str(cfgp), _WEI, '-o', str(tmp_path / 'o3')]) == 1
    assert 'histogram bounds' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Default 2D-histogram export: NAME_2dEH.npz in the output directory.
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_ehist_dumps_2deh_npz_by_default(tmp_path):
    rc = main([_WEI, '-m', 'ehist', '--grid-spacing', '0.8',
               '-o', str(tmp_path)])
    assert rc == 0
    f = tmp_path / 'WEI_2dEH.npz'          # no --save-grids needed
    assert f.exists()
    g = np.load(f)
    frac = np.asarray(g['energy_histogram'])
    assert frac.shape == (5, 14)
    assert abs(frac.sum() - 1.0) < 1e-4    # fractional cell volume
    assert np.asarray(g['energy_histogram_counts']).shape == (5, 14)
    ee = np.asarray(g['energy_histogram_e_edges'])
    assert np.isneginf(ee[0]) and np.isposinf(ee[-1])
    assert 'access_energy_histogram' not in g


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_2deh_npz_includes_access_variant(tmp_path):
    rc = main([_WEI, '-m', 'ehist,acchist', '--grid-spacing', '0.8',
               "--hist-ebins=-16:0:4", '-o', str(tmp_path)])
    assert rc == 0
    g = np.load(tmp_path / 'WEI_2dEH.npz')
    af = np.asarray(g['access_energy_histogram'])
    ac = np.asarray(g['access_energy_histogram_counts'])
    ec = np.asarray(g['energy_histogram_counts'])
    assert af.shape == ec.shape == (5, 6)  # custom 4-bin energy axis
    assert ac.sum() <= ec.sum()
    assert abs(float(af.sum()) - ac.sum() / ec.sum()) < 1e-5
    ge = np.asarray(g['access_energy_histogram_g_edges'])
    assert np.isposinf(ge[-1])


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_no_2deh_npz_without_histogram_methods(tmp_path):
    assert main([_WEI, '-m', 'pld', '--grid-spacing', '0.9',
                 '-o', str(tmp_path)]) == 0
    assert not (tmp_path / 'WEI_2dEH.npz').exists()


@pytest.mark.skipif(not os.path.exists(_WEI), reason='WEI.cif fixture')
def test_no_cross_run_config_leak(tmp_path):
    # a CLI run with custom bins must NOT leak hist bounds into later
    # main() calls in the same process (shallow-copy bug of v1.2.0)
    d1, d2 = tmp_path / 'r1', tmp_path / 'r2'
    assert main([_WEI, '-m', 'ehist', '--hist-ebins=-20:0:4',
                 '--grid-spacing', '0.8', '-o', str(d1)]) == 0
    assert main([_WEI, '-m', 'ehist', '--grid-spacing', '0.8',
                 '-o', str(d2)]) == 0
    ee = np.asarray(np.load(d2 / 'WEI_2dEH.npz')['energy_histogram_e_edges'])
    assert np.isneginf(ee[0]) and np.isposinf(ee[-1])   # reference again
