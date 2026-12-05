"""Regression: winding-UF kernels must address the per-edge planes
(pu/pv/W/g at offsets k*E + i) in 64-bit once 3*E crosses 2**31.

Found on a 37.5 A cell at 0.1 A spacing, where the LCD validity rule's
2x2x2 replication pushes the bond count to E ~ 1.15e9: _find_kernel
crashed with 'illegal memory access' at exactly the plane-3 boundary.

The probe runs in a SUBPROCESS because an illegal access poisons the
whole CUDA context (which would cascade through the rest of the suite).
Skips unless the GPU has enough free memory for the aliased probe
(~23 GiB, plus slack).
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
import triton
from gporeu.pld import _find_kernel

E = 1_145_778_600             # 3E > 2**31: plane-3 offsets exceed int32
n = 4
uv = torch.zeros(E, dtype=torch.int32, device='cuda')
ru = torch.empty(E, dtype=torch.int32, device='cuda')
pvp = torch.empty(3, E, dtype=torch.int32, device='cuda')
par = torch.arange(n, dtype=torch.int32, device='cuda')
pot = torch.zeros(3, n, dtype=torch.int32, device='cuda')
ofl = torch.zeros(1, dtype=torch.int32, device='cuda')
_find_kernel[(triton.cdiv(E, 512),)](uv, uv, par, pot, ru, ru, pvp, pvp,
                                     E, n, 16, ofl, BLOCK=512, num_warps=4)
torch.cuda.synchronize()
assert int(ofl[0]) == 0 and int(ru[0]) == 0
"""


def test_find_kernel_planes_beyond_int32(tmp_path):
    free, _total = torch.cuda.mem_get_info()
    if free < int(34e9):
        pytest.skip(f'probe needs ~23 GiB, GPU has {free / 1e9:.1f} GiB free')
    src = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'src')
    script = tmp_path / 'probe.py'
    script.write_text(PROBE.format(src=src))
    rc = subprocess.run([sys.executable, str(script)],
                        capture_output=True, text=True, timeout=1800)
    assert rc.returncode == 0, (
        'winding-UF kernel faulted at E=1.15e9 bonds (int32 plane-offset '
        'overflow?):\n' + rc.stdout[-800:] + rc.stderr[-1500:])
