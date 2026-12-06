"""Regression: the union-find bond scans must be 64-bit-safe once the
bond list E crosses 2**31.

Found in the same 4x4x4 escalation as test_grid_bigE: an open (74 %
void) material at 0.1-0.113 A puts ~2-2.7e9 bonds through
percolate.ij_pairs -> components(); inside _cc_merge_kernel the
edge base 'pid * BLOCK' overflowed int32, faulting the cross-flag
store. ij_pairs now hands components() the STRIDED columns of one
packed (E, 2) int32 buffer, so this probe also pins the stride path.

E is deliberately below 2**32: edge indices travel packed in the low
32 bits of the Boruvka best-edge atomics and must survive as
UNSIGNED values there.
"""
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)

PROBE = r"""
import sys
import torch
sys.path.insert(0, {src!r})
from gporeu.utils.union_find import components

E = 2_400_000_000                 # > 2**31 bonds; pid*BLOCK must be int64
pairs = torch.zeros(E, 2, dtype=torch.int32, device='cuda')
pairs[E - 1, 1] = 1               # one real bond (0, 1) at the top block
roots = components(8, pairs[:, 0], pairs[:, 1])   # strided columns
assert int(roots[0]) == int(roots[1]), 'high-bond union lost'
assert int(roots[3]) == 3
"""


def test_components_beyond_int32_bonds(tmp_path):
    free, _total = torch.cuda.mem_get_info()
    if free < int(30e9):
        pytest.skip(f'probe needs ~24 GiB, GPU has {free / 1e9:.1f} GiB free')
    src = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'src')
    script = tmp_path / 'probe.py'
    script.write_text(PROBE.format(src=src))
    rc = subprocess.run([sys.executable, str(script)],
                        capture_output=True, text=True, timeout=3600)
    assert rc.returncode == 0, (
        'components() failed on a 2.4e9-bond strided list '
        '(int32 pid*BLOCK or stride regression?):\n'
        + rc.stdout[-800:] + rc.stderr[-1500:])
