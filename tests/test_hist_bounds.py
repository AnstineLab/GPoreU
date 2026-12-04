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
