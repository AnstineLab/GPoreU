"""Regression: default cap on LCD-driven (rule 2b) supercell growth.

Highly skewed open structures (fixture SKEW.cif: 26.6 A rhombohedron,
119.35 deg angles, LCD 17.5 A) need a 4x4x4 = 64-cell expansion purely
to satisfy rule 2b -- a 64x lattice that OOMs most single GPUs. The
default max_supercell_cells = 8 keeps the cheap rule-2a geometry and
any cheap LCD growth <= 8 cells, skips growth beyond the cap and says
so loudly; the flag restores the exact (64-cell) size.
"""
import os

import pytest

from gporeu.cli import main

_CIF = os.path.join(os.environ.get('GPOREU_TEST_CIF_DIR', ''), 'SKEW.cif')
SKEW = pytest.mark.skipif(not os.path.exists(_CIF), reason='SKEW.cif fixture')


def _run(tmp_path, *extra):
    out = tmp_path / 'out'
    rc = main([_CIF, '-m', 'pld', '--grid-spacing', '0.2',
               '-o', str(out), '-q', *extra])
    assert rc == 0
    return (out / 'SKEW.summary').read_text()


@SKEW
def test_default_caps_growth_with_warning(tmp_path):
    text = _run(tmp_path)
    # capped: lattice stays at the 2x2x2 rule-2a size (266 per edge at 0.2)
    assert 'grid             : 266 x 266 x 266' in text
    assert '532 x 532 x 532' not in text
    assert 'would need 4x4x4' in text
    assert 'capped' in text and '--max-supercell-cells' in text
    assert 'lower bound' in text


@SKEW
def test_flag_lifts_cap_to_valid_size(tmp_path):
    text = _run(tmp_path, '--max-supercell-cells', '64')
    assert 'grid             : 532 x 532 x 532' in text
    assert 'lcd-supercell    : 4x4x4' in text
    assert 'capped' not in text


@SKEW
def test_zero_means_absolute_bound(tmp_path):
    text = _run(tmp_path, '--max-supercell-cells', '0')
    assert 'grid             : 532 x 532 x 532' in text
