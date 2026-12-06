"""Regression: get_clusters / components must be memory-frugal on huge
lattices and behavior-identical to the naive construction.

Found on the 4x4x4 / 0.1-0.113 A regression case: the
in_edges scatter allocated a SECOND full int64 copy of the (up to
~2e9-entry) bond list via torch.cat(...).to(long), components() made
contiguous int32 copies of its strided column views, and roots/clusters
stayed int64 -- tens of GiB of avoidable transients on top of an
already huge working set.

The optimized path must produce exactly the same access masks and
percolation flags as the reference (including when handed the strided
column views that ij_pairs produces).
"""
import pytest

import torch

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('CUDA GPU required', allow_module_level=True)

from gporeu.percolate import get_clusters, ij_pairs


def _reference_get_clusters(pairs, nx, ny, nz):
    """The pre-optimization implementation, semantics copied verbatim."""
    from gporeu.utils.union_find import components
    N = nx * ny * nz
    roots = components(N, pairs[:, 0].clone(), pairs[:, 1].clone())
    in_edges = torch.zeros(N, dtype=torch.bool, device=pairs.device)
    in_edges[torch.cat([pairs[:, 0], pairs[:, 1]]).to(torch.long)] = True
    clusters = torch.where(in_edges, roots,
                           torch.full_like(roots, -1)).view(nx, ny, nz)
    percs, flags = [], []
    pairs_faces = ((clusters[0, :, :], clusters[-1, :, :]),
                   (clusters[:, 0, :], clusters[:, -1, :]),
                   (clusters[:, :, 0], clusters[:, :, -1]))
    for lo, up in pairs_faces:
        lo, up = lo.reshape(-1), up.reshape(-1)
        common = torch.unique(lo[torch.isin(lo, up)])
        percs.append(common)
        flags.append(len(common) > 1)
    percolated = torch.unique(torch.concatenate(percs))
    percolated = percolated[percolated != -1]
    mask = torch.isin(clusters.view(-1), percolated)
    return mask, tuple(flags)


@pytest.mark.parametrize('shape,occupancy', [
    ((17, 13, 11), 0.2),
    ((40, 33, 29), 0.55),
    ((64, 64, 64), 0.3),
    ((96, 32, 8), 0.8),
])
def test_get_clusters_matches_reference(shape, occupancy):
    g = torch.Generator().manual_seed(101 + shape[0])
    O = (torch.rand(*shape, generator=g) < occupancy).cuda()
    pairs = ij_pairs(O)                       # strided columns on purpose
    m1, fx1 = (lambda r: (r[0], r[1:]))(get_clusters(pairs, *shape))
    m0, fx0 = _reference_get_clusters(pairs, *shape)
    assert torch.equal(m1, m0) and fx1 == fx0
