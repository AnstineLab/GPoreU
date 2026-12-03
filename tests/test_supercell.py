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
    assert tau == pytest.approx(2.4 * (1.82 + 4.008 / 2))
    assert rep == (1, 2, 2)
    assert np.allclose(widths, [13., 4.96, 8.18])


def test_counts_tiny_cube():
    rep, tau, widths = auto_supercell_counts(np.diag([2.5, 2.5, 2.5]),
                                             atom_sigma_max=3.431)
    assert rep == (4, 4, 4)          # ceil(T / 2.5) with T = 2.4*(1.82+1.7155)


def test_counts_large_isotropic():
    rep, tau, widths = auto_supercell_counts(np.diag([43.8569] * 3),
                                             atom_sigma_max=4.008)
    assert rep == (1, 1, 1)


def test_counts_exact_tau_boundary():
    # Width exactly tau must pass without replication (epsilon semantics).
    tau = 2.4 * (1.82 + 4.27 / 2)
    rep, _, _ = auto_supercell_counts(np.diag([tau] * 3), atom_sigma_max=4.27)
    assert rep == (1, 1, 1)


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
        assert auto_supercell_counts(cell, atom_sigma_max=sigma)[0] == (1, 1, 1)


def test_counts_v2_boundary_and_knob():
    tau_T = 2.4 * (1.82 + 4.01 / 2)
    # width EXACTLY tau passes (epsilon semantics preserved) ...
    assert auto_supercell_counts(np.diag([tau_T] * 3),
                                 atom_sigma_max=4.01)[0] == (1, 1, 1)
    # ... and a user-raised kappa reaches the formula (Review Focus 2):
    rep, tau2, _ = auto_supercell_counts(np.diag([12.0] * 3),
                                         atom_sigma_max=4.01, kappa_mi=1.1)
    assert tau2 == pytest.approx(1.1 * (1.82 + 4.01 / 2))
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


# ---------------------------------------------------------------------------
# prepare_input integration (needs CUDA).
# ---------------------------------------------------------------------------

torch = pytest.importorskip('torch')

if not torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)

from gporeu.utils.structure import prepare_input  # noqa: E402


TINY_CIF = """data_test
_cell_length_a 6.0
_cell_length_b 6.0
_cell_length_c 6.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu 0.1 0.1 0.1
Cu 0.6 0.2 0.3
O  0.4 0.5 0.9
"""


def _write_cif(tmp_path, length):
    text = TINY_CIF.replace('6.0\n', f'{length:.1f}\n', 3)
    cif = tmp_path / 'tiny.cif'
    cif.write_text(text)
    return str(cif)


def test_prepare_input_tiny_cell_replicates(tmp_path):
    cif = _write_cif(tmp_path, 6.0)
    data = prepare_input(cif, 0.5)
    # v2: T = 2.4*(1.82 + sigma_O 3.118/2) = 8.11 > 6.0 in every direction.
    assert tuple(data['replicate']) == (2, 2, 2)
    assert float(data['volume']) == pytest.approx(216.0 * 8)
    assert data['coord'].shape == (3 * 8, 3)
    assert float(data['supercell_tau']) == pytest.approx(
        2.4 * (1.82 + 3.118 / 2), abs=1e-3)
    off = prepare_input(cif, 0.5, auto_supercell=False)
    assert tuple(off['replicate']) == (1, 1, 1)
    assert float(off['volume']) == pytest.approx(216.0)
    assert 'supercell_tau' not in off


def test_prepare_input_no_op_on_healthy_cell(tmp_path):
    cif = _write_cif(tmp_path, 25.0)
    data = prepare_input(cif, 1.0)
    assert tuple(data['replicate']) == (1, 1, 1)
    assert float(data['volume']) == pytest.approx(25.0 ** 3)
    assert 'supercell_widths' not in data


def test_prepare_input_forced_replicate(tmp_path):
    # Thin cell: rule 2a alone replicates (2,2,2); forced (4,1,1) raises the
    # final replication to elementwise max, (4,2,2), and is recorded verbatim.
    cif = _write_cif(tmp_path, 5.0)
    plain = prepare_input(cif, 0.5)
    assert tuple(plain['auto_replicate']) == (2, 2, 2)
    assert tuple(plain['forced_replicate']) == (1, 1, 1)
    assert tuple(plain['replicate']) == (2, 2, 2)
    assert plain['coord'].shape == (3 * 8, 3)
    assert np.allclose(plain['cell_widths0'], 5.0)
    assert plain['used_widths'][0] == pytest.approx(10.0, rel=1e-5)

    forced = prepare_input(cif, 0.5, forced_replicate=(4, 1, 1))
    assert tuple(forced['forced_replicate']) == (4, 1, 1)
    assert tuple(forced['replicate']) == (4, 2, 2)
    assert forced['coord'].shape == (3 * 16, 3)
    assert forced['used_widths'][0] == pytest.approx(20.0, rel=1e-5)

    off = prepare_input(cif, 0.5, auto_supercell=False,
                        forced_replicate=(1, 1, 1))
    assert tuple(off['replicate']) == (1, 1, 1)
    assert off['coord'].shape == (3, 3)
    assert tuple(off['auto_replicate']) == (1, 1, 1)
    assert 'supercell_tau' not in off


# ---------------------------------------------------------------------------
# CLI / config surface.
# ---------------------------------------------------------------------------

from gporeu.cli import DEFAULT_CONFIG, main  # noqa: E402


def test_default_config_has_auto_supercell():
    assert DEFAULT_CONFIG['auto_supercell'] is True


def _atoms_line(text):
    return next(l for l in text.splitlines()
                if l.strip().startswith('atoms'))


def test_cli_flag_sets_config(tmp_path, capsys):
    cif = _write_cif(tmp_path, 6.0)
    out = tmp_path / 'off'
    rc = main([cif, '--no-auto-supercell', '-o', str(out)])
    assert rc == 0
    text = (out / 'tiny.summary').read_text()
    assert 'auto-supercell' not in text
    assert _atoms_line(text).rstrip().endswith(': 3')

    out2 = tmp_path / 'on'
    rc = main([cif, '-o', str(out2)])
    assert rc == 0
    text2 = (out2 / 'tiny.summary').read_text()
    assert 'auto-supercell   : 2x2x2' in text2
    assert _atoms_line(text2).rstrip().endswith(': 24')
