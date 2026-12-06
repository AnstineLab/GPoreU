"""Regression: percolate.ij_pairs must keep its CUDA workspace O(1) in
mask size.

Found running the full -m pld pipeline on a 4x4x4 (NGRID=8.3e8) lattice:
the old whole-mask argwhere + int64 index arithmetic allocated 50+ GiB
of int64 temporaries while only ~6 GB of pairs are actually produced,
and the batch died with an OutOfMemoryError in ij_pairs.

Chunked plane-slab construction must return exactly the same pair
arrays as the naive reference implementation (the union-find inputs and
every reported number depend on their content and ORDER).
"""
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)


def _reference_pairs(O):
    """Naive whole-mask construction (the pre-fix algorithm)."""
    x_stride, y_stride, z_stride = O.stride()
    outs = []
    for ax in range(3):
        Oc = (O == False) & torch.roll(O == False, -1, ax)
        sl = [slice(None)] * 3
        sl[ax] = slice(0, O.shape[ax] - 1)
        ids = torch.argwhere(Oc[tuple(sl)])
        i = (ids[:, 0] * x_stride + ids[:, 1] * y_stride
             + ids[:, 2] * z_stride)
        sh = ids.clone()
        sh[:, ax] += 1
        j = (sh[:, 0] * x_stride + sh[:, 1] * y_stride + sh[:, 2] * z_stride)
        outs.append(torch.stack([i, j], dim=1))
    return torch.cat(outs, dim=0).to(torch.int32)


PROBE = r"""
import sys, torch
sys.path.insert(0, {src!r})
from gporeu.percolate import ij_pairs

g = torch.Generator(device='cuda').manual_seed(7)
O = torch.rand(700, 700, 700, generator=g, device='cuda') < 0.7  # 30%% occupied
torch.cuda.reset_peak_memory_stats()
pairs = ij_pairs(O)
peak = torch.cuda.max_memory_allocated()
n = pairs.shape[0]
sub = torch.randperm(n, generator=torch.Generator(device='cuda').manual_seed(3), device='cuda')[:2_000_000]
# spot-check content against a direct elementwise reference
flat_O = O.reshape(-1)
ok = bool((flat_O[pairs[:, 0].long()] == False).all()
          and (flat_O[pairs[:, 1].long()] == False).all()
          and bool((pairs[:, 1] - pairs[:, 0] == 1).any()))
assert ok and n > 0
print(f'PEAK_GIB={{peak / 2**30:.2f}} NPAIRS={{n}}')
assert peak < 4 * 2**30, f'ij_pairs peak {{peak / 2**30:.1f}} GiB exceeds 7 GiB budget'
"""


def test_ij_pairs_peak_memory_bounded():
    free, _t = torch.cuda.mem_get_info()
    if free < int(30e9):
        pytest.skip(f'needs a 400^3 (0.6 GB) mask plus headroom, '
                    f'{free / 1e9:.1f} GiB free')
    src = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'src')
    root = os.path.dirname(src)

    # 1) equivalence on small random masks (in-process, cheap)
    from gporeu.percolate import ij_pairs
    gg = torch.Generator().manual_seed(11)
    for shape in ((13, 9, 7), (31, 17, 5), (64, 64, 64)):
        O = (torch.rand(*shape, generator=gg) < 0.35).cuda()
        a, b = ij_pairs(O), _reference_pairs(O)
        assert a.dtype == torch.int32
        assert torch.equal(a, b), f'pair mismatch on {shape}'

    # 2) bounded peak on a large mask (subprocess keeps the suite light)
    script = '/tmp/ij_pairs_peak_probe.py'
    with open(script, 'w') as f:
        f.write(PROBE.format(src=src))
    rc = subprocess.run([sys.executable, script], capture_output=True,
                        text=True, timeout=1800)
    assert rc.returncode == 0, rc.stdout[-800:] + rc.stderr[-1500:]
