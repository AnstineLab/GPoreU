"""Regression: the lattice kernel must address grid-point coordinates
(grid_ptr + pid * 3) in 64-bit once 3*NGRID crosses 2**31.

Found on a 26.6 A skewed cell at 0.1 A spacing, where rule 2a (2x2x2)
plus the LCD validity rule 2b (4x4x4, LCD 17.5 A) pushes NGRID to
1.2e9: GPoreU_Lattice_Kernel crashed with 'illegal memory access'
inside the grids step of `gporeu -m pld --grid-spacing 0.1`.

Like the pld bigE probe, the illegal access poisons the whole CUDA
context, so the probe runs in a SUBPROCESS. Skips unless the GPU has
enough free memory for the aliased probe (~28 GiB, plus slack).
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
from gporeu.grid import GPoreU_Lattice_Kernel

NGRID = 1_432_000_000            # 3*NGRID = 4.3e9 > 2**31: pid*3 overflows
NATOMS = 8448
grid = torch.zeros(NGRID, 3, device='cuda', dtype=torch.float32)
coord = torch.rand(NATOMS, 3, device='cuda') * 20.0
cell_flat = torch.zeros(18, device='cuda')
cell_flat[0] = cell_flat[4] = cell_flat[8] = 100.0
cell_flat[9] = cell_flat[13] = cell_flat[17] = 0.01
rad = torch.full((NGRID,), float('nan'), device='cuda')
geo = torch.empty(NGRID, dtype=torch.bool, device='cuda')
he = torch.empty(NGRID, dtype=torch.bool, device='cuda')
n2 = torch.empty(NGRID, dtype=torch.bool, device='cuda')
hej = torch.empty(NGRID, device='cuda')
nej = torch.empty(NGRID, device='cuda')
f1 = torch.ones(1, device='cuda')
sig = torch.rand(NATOMS, device='cuda') + 2.0
GPoreU_Lattice_Kernel[(NGRID,)](coord, grid, cell_flat, rad, geo, he, n2,
                                hej, nej, NGRID, NATOMS, sig, f1, f1, sig,
                                f1, f1, num_warps=4)
torch.cuda.synchronize()
# high-pid stores must have landed (int64 addressing): rad is written for
# every point (0.0 bookkeeping on occupied), so finite at the far end
assert bool(torch.isfinite(rad[NGRID - 1]))
"""


def test_lattice_kernel_beyond_int32(tmp_path):
    free, _total = torch.cuda.mem_get_info()
    if free < int(48e9):
        pytest.skip(f'probe needs ~39 GiB, GPU has {free / 1e9:.1f} GiB free')
    src = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'src')
    script = tmp_path / 'probe.py'
    script.write_text(PROBE.format(src=src))
    rc = subprocess.run([sys.executable, str(script)],
                        capture_output=True, text=True, timeout=3600)
    assert rc.returncode == 0, (
        'lattice kernel faulted at NGRID=1.43e9 grid points '
        '(int32 pid*3 offset overflow?):\n'
        + rc.stdout[-800:] + rc.stderr[-1500:])
