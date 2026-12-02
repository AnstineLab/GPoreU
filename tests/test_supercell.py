"""Auto-supercell expansion logic (no CUDA required).

Widths, per-axis replication counts, and deterministic structure tiling
as implemented in gporeu.utils.structure.
"""
import numpy as np
import pytest

from gporeu.utils.structure import (auto_supercell_counts, cell_widths,
                                    replicate_structure)


def test_cell_widths_orthogonal():
    cell = np.diag([25., 10., 5.])
    assert np.allclose(cell_widths(cell), [25., 10., 5.])


def test_cell_widths_skewed():
    a = np.array([10., 0., 0.])
    b = np.array([5., 5. * np.sqrt(3.), 0.])
    c = np.array([0., 0., 5.])
    cell = np.stack([a, b, c])
    V = abs(np.linalg.det(cell))
    expect = [V / np.linalg.norm(np.cross(b, c)),
              V / np.linalg.norm(np.cross(c, a)),
              V / np.linalg.norm(np.cross(a, b))]
    assert np.allclose(cell_widths(cell), expect)
    assert np.isclose(cell_widths(cell)[2], 5.0)


def test_counts_al_like():
    cell = np.diag([13., 4.96, 8.18])
    rep, tau, widths = auto_supercell_counts(cell, atom_sigma_max=4.008)
    assert rep == (1, 2, 1)
    assert tau == pytest.approx(7.738)
    assert np.allclose(widths, [13., 4.96, 8.18])


def test_counts_tiny_cube():
    rep, tau, widths = auto_supercell_counts(np.diag([2.5, 2.5, 2.5]),
                                             atom_sigma_max=3.431)
    assert rep == (3, 3, 3)


def test_counts_large_isotropic():
    rep, tau, widths = auto_supercell_counts(np.diag([43.8569] * 3),
                                             atom_sigma_max=4.008)
    assert rep == (1, 1, 1)


def test_counts_exact_tau_boundary():
    # Width exactly tau (4.27 + 3.73 = 8.0) must pass without replication.
    rep, tau, widths = auto_supercell_counts(np.diag([8., 8., 8.]),
                                             atom_sigma_max=4.27,
                                             max_probe_sigma=3.73)
    assert rep == (1, 1, 1)


def test_counts_deterministic():
    cell = np.diag([13., 4.96, 8.18])
    first = auto_supercell_counts(cell, atom_sigma_max=4.008)
    second = auto_supercell_counts(cell, atom_sigma_max=4.008)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert np.allclose(first[2], second[2])


def test_replicate_structure_tiling():
    a = np.array([6., 0., 0.])
    cell = np.stack([a, [0., 7., 0.], [0., 0., 8.]])
    coord = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    numbers = [13, 8]
    types = ['Al', 'O']
    charges = [0.5, -0.5]
    c2, n2, t2, q2, cell2 = replicate_structure(coord, numbers, types,
                                                charges, cell, (2, 1, 1))
    assert c2.shape == (4, 3)
    assert np.allclose(c2[:2], coord)
    assert np.allclose(c2[2:], coord + a)
    assert np.allclose(cell2[0], 2 * a)
    assert np.allclose(cell2[1:], cell[1:])
    assert list(n2) == [13, 8, 13, 8]
    assert list(q2) == [0.5, -0.5, 0.5, -0.5]
    assert t2 == ['Al', 'O', 'Al', 'O']


def test_replicate_structure_identity():
    cell = np.diag([6., 7., 8.])
    coord = np.array([[0.1, 0.2, 0.3]])
    c2, n2, t2, q2, cell2 = replicate_structure(coord, [13], ['Al'], [0.5],
                                                cell, (1, 1, 1))
    assert np.allclose(c2, coord)
    assert list(n2) == [13]
    assert t2 == ['Al']
    assert list(q2) == [0.5]
    assert np.allclose(cell2, cell)
