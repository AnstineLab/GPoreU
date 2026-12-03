"""Method/dependency-resolution logic tests (no GPU required)."""
import pytest

from gporeu.cli import (DEFAULT_CONFIG, METHODS, STEP_ORDER, STEP_REQUIRES,
                        deep_merge, load_config, plan_steps, resolve_method)


def test_all_methods_resolve():
    for m in METHODS:
        assert resolve_method(m) == m
    for m, spec in METHODS.items():
        for alias in spec.get('aliases', []):
            assert resolve_method(alias) == m


def test_unknown_method_raises():
    with pytest.raises(KeyError):
        resolve_method('does-not-exist')


def test_plan_is_topological():
    steps, _ = plan_steps(list(METHODS))
    pos = {s: i for i, s in enumerate(steps)}
    for s in steps:
        for dep in STEP_REQUIRES[s]:
            assert pos[dep] < pos[s], f'{dep} must precede {s}'


def test_energy_histogram_pulls_energy_grid_and_grids():
    steps, _ = plan_steps(['energy_histogram'])
    assert steps == ['grids', 'energy_grid', 'energy_hist']


def test_pld_pulls_connectivity_for_adjacency():
    steps, _ = plan_steps(['pld'])
    assert steps == ['grids', 'connectivity', 'pld']


def test_subset_skips_unrelated_steps():
    steps, _ = plan_steps(['pore_size_distribution', 'pld'])
    assert 'network' not in steps
    assert 'energy_grid' not in steps
    assert 'energy_hist' not in steps
    assert steps == ['grids', 'connectivity', 'psd', 'pld']


def test_default_plan_covers_everything():
    # The default method set excludes opt-in steps (histogram variants);
    # the default plan must equal the canonical STEP_ORDER restricted to
    # steps the defaults actually need, in canonical order.
    steps, _ = plan_steps(DEFAULT_CONFIG['methods'])
    needed = set()
    for m in DEFAULT_CONFIG['methods']:
        for s in METHODS[m]['steps']:
            frontier = [s]
            while frontier:
                cur = frontier.pop()
                if cur not in needed:
                    needed.add(cur)
                    frontier += STEP_REQUIRES[cur]
    expected = [s for s in STEP_ORDER if s in needed]
    assert steps == expected


def test_every_step_reachable_from_some_method():
    reachable = set()
    for m, d in METHODS.items():
        frontier = list(d['steps'])
        while frontier:
            cur = frontier.pop()
            if cur not in reachable:
                reachable.add(cur)
                frontier += STEP_REQUIRES[cur]
    assert reachable == set(STEP_ORDER)


def test_why_explains_chains():
    from gporeu.cli import STEP_LABELS
    steps, why = plan_steps(['energy_histogram'])
    assert why['energy_hist'].startswith('method')
    assert STEP_LABELS['energy_hist'] in why['energy_grid']
    assert STEP_LABELS['energy_grid'] in why['grids']


def test_deep_merge_nested_override():
    cfg = deep_merge(DEFAULT_CONFIG,
                     {'energy': {'rcut': 9.0}, 'grid_spacing': 0.5})
    assert cfg['energy']['rcut'] == 9.0
    assert cfg['energy']['images'] is True          # untouched key kept
    assert cfg['grid_spacing'] == 0.5


def test_load_config_ignores_comment_keys(tmp_path):
    p = tmp_path / 's.json'
    p.write_text('{"_note": "hi", "grid_spacing": 0.6}')
    cfg = load_config(p)
    assert '_note' not in cfg
    assert cfg['grid_spacing'] == 0.6
    assert cfg['methods'] == DEFAULT_CONFIG['methods']


# ---------------------------------------------------------------------------
# Minimum-image validity knobs and the LCD iteration decision (Task 3).
# ---------------------------------------------------------------------------

from gporeu.cli import MAX_LCD_CELLS, _lcd_next_replicate  # noqa: E402


def test_default_config_has_validity_knobs():
    assert DEFAULT_CONFIG['kappa_mi'] == 2.4
    assert DEFAULT_CONFIG['lcd_margin'] == 1.1


def test_load_config_overrides_kappa(tmp_path):
    p = tmp_path / 's.json'
    p.write_text('{"kappa_mi": 1.0}')
    cfg = load_config(p)
    assert cfg['kappa_mi'] == 1.0
    assert cfg['lcd_margin'] == DEFAULT_CONFIG['lcd_margin']


def test_lcd_next_replicate_minimal():
    # Base widths 7.36 (YEFNEC), inflated 1x1 LCD 12.2 -> smallest
    # per-axis multipliers covering 1.1 * LCD: ceil(13.42 / 7.36) = 2.
    assert _lcd_next_replicate([7.36] * 3, 12.2, 1.1, None) == (2, 2, 2)


def test_lcd_next_replicate_satisfied_is_none():
    # 2x2x2 YEFNEC: converged LCD 7.0 vs widths 18.04 -> inert.
    assert _lcd_next_replicate([18.04] * 3, 7.0, 1.1, None) is None


def test_lcd_next_replicate_never_shrinks():
    nxt = _lcd_next_replicate([10., 4., 4.], 12.5, 1.1, (1, 2, 2))
    assert nxt == (2, 4, 4)


def test_lcd_next_replicate_unbounded_growth():
    # The helper no longer enforces the cap (the loop does, visibly): it
    # reports the unrestricted minimal growth.
    assert _lcd_next_replicate([3.] * 3, 30.0, 1.1, None) == (11, 11, 11)


# ---------------------------------------------------------------------------
# End-to-end LCD iteration (GPU, uses the YEFNEC pacman fixture).
# ---------------------------------------------------------------------------

import copy  # noqa: E402
import os  # noqa: E402

_torch = pytest.importorskip('torch')
if not _torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)

from gporeu.cli import run_one  # noqa: E402

_YEFNEC = os.path.join(os.environ.get('GPOREU_TEST_CIF_DIR') or '',
                       'YEFNEC.cif')


@pytest.mark.skipif(not os.path.exists(_YEFNEC), reason='YEFNEC.cif fixture')
def test_lcd_iteration_inert_on_rule2a_fixed_cell(tmp_path):
    # YEFNEC: rule 2a fires (2,2,2); the used widths then already cover
    # 1.1 x LCD -> rule 2b must stay inert on top of a fixed cell.
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['porosity', 'ffv', 'pld']
    cfg['grid_spacing'] = 0.2
    cfg['output']['outdir'] = str(tmp_path)
    data, *_ = run_one(_YEFNEC, cfg)
    assert tuple(data['auto_replicate']) == (2, 2, 2)
    assert data.get('lcd_supercell_replicate', (1, 1, 1)) == (1, 1, 1)
    assert float(data['ffv']) == pytest.approx(0.694, abs=0.01)


@pytest.mark.skipif(not os.path.exists(_YEFNEC), reason='YEFNEC.cif fixture')
def test_lcd_iteration_fires_when_rule2a_neutralised(tmp_path, capsys):
    # kappa_mi=1.0 turns rule 2a inert at 0.5 A spacing; the inflated 1x1
    # LCD (~12 A) must drive the post-pass replication.
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['porosity', 'ffv', 'pld']
    cfg['grid_spacing'] = 0.5
    cfg['kappa_mi'] = 1.0
    cfg['output']['outdir'] = str(tmp_path)
    data, *_ = run_one(_YEFNEC, cfg)
    assert tuple(data['auto_replicate']) == (1, 1, 1)
    rep = data['lcd_supercell_replicate']
    assert rep[0] * rep[1] * rep[2] > 1


@pytest.mark.skipif(not os.path.exists(_YEFNEC), reason='YEFNEC.cif fixture')
def test_no_auto_supercell_disables_lcd_iteration(tmp_path, capsys):
    # Review Focus 3: one switch governs both rules; with the feature off,
    # no forced replication is recorded and no warning is emitted.
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['porosity', 'ffv', 'pld']
    cfg['grid_spacing'] = 0.5
    cfg['kappa_mi'] = 1.0
    cfg['auto_supercell'] = False
    cfg['output']['outdir'] = str(tmp_path)
    data, *_ = run_one(_YEFNEC, cfg)
    assert 'lcd_supercell_replicate' not in data
    out = capsys.readouterr().out
    assert 'lcd-supercell warning' not in out


# ---------------------------------------------------------------------------
# Summary lines for the two replication rules (Task 4).
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

from gporeu.cli import format_summary  # noqa: E402

_TINY_CIF = """data_test
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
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


def _summary_data(tmp_path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['porosity']
    cfg['grid_spacing'] = 1.0
    cfg['output']['outdir'] = str(tmp_path)
    cif = tmp_path / 'tiny.cif'
    cif.write_text(_TINY_CIF)
    data, steps, _why, timings = run_one(str(cif), cfg)
    return data, cfg, cif, steps, timings


def _fmt(tmp_path, **override):
    data, cfg, cif, steps, timings = _summary_data(tmp_path)
    data.update(override)
    return format_summary(data, Path(cif), cfg, ['porosity'], steps, timings)


def test_summary_shows_both_replication_lines(tmp_path):
    text = _fmt(tmp_path, lcd_supercell_replicate=(4, 4, 2),
                supercell_tau=8.109, lcd=9.9)
    # rule-2a line: the RECORDED auto tuple (real run: (2,2,2), T=8.11).
    assert 'auto-supercell   : 2x2x2' in text
    assert 'lcd-supercell    : 4x4x2' in text


def test_summary_omits_lcd_line_when_inert(tmp_path):
    text = _fmt(tmp_path)
    assert 'auto-supercell   : 2x2x2' in text
    assert 'lcd-supercell' not in text


# ---------------------------------------------------------------------------
# Cap exhaustion and degenerate-LCD paths (final-review fix pass).
# ---------------------------------------------------------------------------

def test_lcd_next_replicate_degenerate_lcd_is_inert():
    for bad in (float('nan'), float('inf'), -1.0):
        assert _lcd_next_replicate([10.] * 3, bad, 1.1, None) is None


@pytest.mark.skipif(not os.path.exists(_YEFNEC), reason='YEFNEC.cif fixture')
def test_cap_warning_visible_in_default_mode(tmp_path, capsys):
    # Review Focus 5 in DEFAULT verbosity: a cap-refused replication must
    # still leave exactly one visible record and a complete summary.
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['methods'] = ['porosity', 'ffv', 'pld']
    cfg['grid_spacing'] = 0.5
    cfg['kappa_mi'] = 1.0            # rule 2a inert -> inflated 1x1 LCD
    cfg['lcd_margin'] = 20.0         # demand beyond the 64-cell product cap
    cfg['output']['outdir'] = str(tmp_path)
    from gporeu.cli import main as _m
    assert _m(['-c', _write_margin_cfg(tmp_path), _YEFNEC,
               '-o', str(tmp_path)]) == 0
    summary = (tmp_path / 'YEFNEC.summary').read_text()
    assert summary.count('lcd-supercell warning') == 1
    assert 'lower bound' in summary
    assert 'LCD' in summary                      # results still reported


def _write_margin_cfg(tmp_path):
    import json
    p = tmp_path / 'cap.json'
    p.write_text(json.dumps({'grid_spacing': 0.5, 'kappa_mi': 1.0,
                             'lcd_margin': 20.0, 'methods':
                             ['porosity', 'ffv', 'pld']}))
    return str(p)
