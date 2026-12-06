"""
Connectivity and accessibility.

Builds periodic nearest-neighbour bond lists (interior and wrapping face
pairs), clusters accessible lattice points (Triton union-find), decides
per-direction percolation from labels shared between opposite faces, and
computes the helium-accessible and geometric pore volumes.
"""

import torch

from .utils.union_find import components

def GPoreU_percolate(_input):

    """Connectivity stage.

        Builds the interior and periodic neighbour pair lists, clusters the
        accessible points (Triton union-find), decides per-direction
        percolation for the He, N2 and geometric masks, and computes the
        helium-accessible and geometric pore volumes.  Returns a dict of the
        pair lists, cluster labels, percolation flags and volumes.
    """


    # Unpack the pipeline dict.
    nx           =           _input['nx']
    ny           =           _input['ny']
    nz           =           _input['nz']
    geo_grid_occ = _input['geo_grid_occ'].view(nx, ny, nz)
    n_grid_occ   =   _input['n_grid_occ'].view(nx, ny, nz)
    he_grid_occ  =  _input['he_grid_occ'].view(nx, ny, nz)
    he_lj_energy = _input['he_lj_energy']
    volume       =       _input['volume']

    # Require CUDA tensors.
    assert geo_grid_occ.is_cuda
    assert   n_grid_occ.is_cuda
    assert  he_grid_occ.is_cuda
    assert  he_lj_energy.is_cuda

    # Nearest-neighbour bond lists (interior + periodic).  The He/N2 bond
    # lists feed only their own clustering: on multi-billion-point lattices
    # of open materials each list is ~10 GiB, so they are released as soon
    # as components() is done (only ij_geo persists in the outputs).
    ij_geo = ij_pairs(geo_grid_occ)
    ij_geo_periodic = periodic_ij_pairs(geo_grid_occ)
    # Connected components over the accessible lattice.
    geo_clusters, geo_perc_x, geo_perc_y, geo_perc_z =  get_clusters(ij_geo, nx, ny, nz)
    ij_he  =  ij_pairs(he_grid_occ)
    he_clusters,  he_perc_x,  he_perc_y,  he_perc_z  =  get_clusters(ij_he,  nx, ny, nz)
    del ij_he
    ij_n   =   ij_pairs(n_grid_occ)
    n_clusters,   n_perc_x,   n_perc_y,    n_perc_z  =  get_clusters(ij_n,   nx, ny, nz)
    del ij_n

    # Helium-accessible pore volume.
    if he_perc_x or he_perc_y or he_perc_z:
           access_he_pore_volume= he_pore_volume(he_lj_energy, he_clusters, volume)
    else:
           access_he_pore_volume=0.0
    # Geometric pore volume.
    if geo_perc_x or geo_perc_y or geo_perc_z:
          access_geo_pore_volume=geo_volume(geo_clusters, volume)
    else:
         access_geo_pore_volume=0.0
    # Network-accessible volumes on the N2-probe network (PoreBlazer's
    # "network accessible" columns): every quantity summed only over
    # points whose probe sits on the N2 percolating clusters.
    NGRID   = nx * ny * nz
    n_net   = n_clusters
    v_po_net    = volume * n_net.sum(dtype=torch.float64)             / NGRID
    net_v_g     = volume * (geo_clusters & n_net).sum(dtype=torch.float64) / NGRID
    _he_on_net  = he_clusters & n_net
    net_fv_po   = n_net.sum(dtype=torch.float64) / NGRID
    net_v_he    = (volume * torch.exp(-4.0 * he_lj_energy[_he_on_net]
                                      / 298.0).sum() / NGRID)
    # Collect results.
    _out = dict(ij_geo                =                ij_geo,
                ij_geo_periodic       =       ij_geo_periodic,
                geo_access            =          geo_clusters,
                he_access             =           he_clusters,
                n_access              =            n_clusters,
                geo_perc_x            =            geo_perc_x,
                geo_perc_y            =            geo_perc_y,
                geo_perc_z            =            geo_perc_z,
                he_perc_x             =             he_perc_x,
                he_perc_y             =             he_perc_y,
                he_perc_z             =             he_perc_z,
                n_perc_x              =              n_perc_x,
                n_perc_y              =              n_perc_y,
                n_perc_z              =              n_perc_z,
                access_he_pore_volume = access_he_pore_volume,
                access_geo_pore_volume=access_geo_pore_volume,
                net_v_po              =              v_po_net,
                net_fv_po             =              net_fv_po,
                net_v_g               =              net_v_g,
                net_v_he              =              net_v_he)
    return _out

def ij_pairs(O: torch.Tensor):

    """Adjacent (linear-index) pairs along +x, +y, +z of mask O.

    Built plane-slab by plane-slab: whole-mask argwhere + int64 index
    arithmetic costs several GB per 1e8 points on multi-billion-point
    lattices (the pairs themselves fit in int32), which OOM'ed the
    4x4x4 / 0.1 A regression case. Chunking bounds the int64 workspace
    independent of NGRID; pair content and ORDER (axis-major, row-major
    within an axis -- the union-find inputs and every downstream number
    depend on it) are identical to the naive construction.
    """

    x_stride, y_stride, z_stride = O.stride()
    if O.numel() > 2 ** 31:
        raise ValueError(
            f'lattice of {O.numel()} points exceeds the int32 point-id '
            f'space ({2 ** 31}); use a coarser --grid-spacing')
    free = (O == False)                      # bool, 1 byte per point
    # Pass 1: exact pair counts by axis from plane-wise neighbour counts.
    # Pass 2: fill a single preallocated (E, 2) int32 buffer slab by slab.
    # (An out-list + concatenate would hold a second full copy of E -- E
    # is ~3 * free-fraction^2 * NGRID ~ 14 GiB on the 74 %-void 4x4x4
    # regression case -- and the three per-probe pair lists stack on top.)
    counts = []
    for ax in range(3):
        n_ax = O.shape[ax] - 1
        if n_ax <= 0:
            counts.append(0)
            continue
        a = torch.narrow(free, ax, 0, n_ax)
        b = torch.narrow(free, ax, 1, n_ax)
        counts.append(int((a & b).sum()))
    total = sum(counts)
    pairs = torch.empty(max(total, 1), 2, dtype=torch.int32,
                        device=O.device)
    if total == 0:
        return pairs[:0]
    off = 0
    for ax in range(3):
        if counts[ax] == 0:
            continue
        n_ax = O.shape[ax] - 1
        slab = O.numel() // O.shape[ax]
        step = max(1, (1 << 23) // max(slab, 1))
        shift = (x_stride, y_stride, z_stride)[ax]
        for s in range(0, n_ax, step):
            e = min(s + step, n_ax)
            sl_a = [slice(None)] * 3
            sl_a[ax] = slice(s, e)
            sl_b = [slice(None)] * 3
            sl_b[ax] = slice(s + 1, e + 1)
            _ids = torch.argwhere(free[tuple(sl_a)] & free[tuple(sl_b)])
            if _ids.numel() == 0:
                continue
            _ids = _ids.to(torch.int64)
            _ids[:, ax] += s
            _i = (_ids[:, 0] * x_stride + _ids[:, 1] * y_stride
                  + _ids[:, 2] * z_stride).to(torch.int32)
            k = _i.numel()
            pairs[off:off + k, 0] = _i
            pairs[off:off + k, 1] = _i + shift
            off += k
    # A nonempty-sum pass guarantees exact packing (off == total).
    return pairs

def periodic_ij_pairs(O: torch.Tensor):

    """Wrap pairs joining opposite faces of mask O along each axis.
    """


    # Strides for the linear (x-major) index.
    x_stride, y_stride, z_stride = O.stride()

    # Wrap pairs across the x faces.
    x_check = ((O[-1,:,:]==False) & (O[0,:,:]==False))
    _ids = torch.argwhere(x_check)
    _ix = (O.shape[0]-1) * x_stride + _ids[:,0] * y_stride + _ids[:,1] * z_stride
    _jx =  _ids[:,0] * y_stride + _ids[:,1] * z_stride

    # Wrap pairs across the y faces.
    y_check = ((O[:,-1,:]==False) & (O[:,0,:]==False))
    _ids = torch.argwhere(y_check)

    _iy = _ids[:,0] * x_stride + (O.shape[1]-1) * y_stride + _ids[:,1] * z_stride
    _jy = _ids[:,0] * x_stride + _ids[:,1] * z_stride


    # Wrap pairs across the z faces.
    z_check = ((O[:,:,-1]==False) & (O[:,:,0]==False))
    _ids = torch.argwhere(z_check)

    _iz = _ids[:,0] * x_stride + _ids[:,1] * y_stride + (O.shape[2]-1) * z_stride
    _jz = _ids[:,0] * x_stride + _ids[:,1] * y_stride


    # Stack the periodic pair arrays.
    _i = torch.concatenate([_ix,_iy,_iz])
    _j = torch.concatenate([_jx,_jy,_jz])

    pairs = torch.concatenate([_i.view(-1,1),_j.view(-1,1)], -1).to(torch.int32)

    return pairs

def get_clusters(ij_pairs: torch.Tensor,
                 nx: int,
                 ny: int,
                 nz: int):

    """Cluster labels for all lattice points via Triton union-find;
        points in no edge carry the -1 sentinel (see face-percolation test).
    """



    # Label clusters (Triton union-find).
    # Connected-component roots; cluster ids are only ever compared for
    # equality below.  Nodes that appear in NO edge (occupied, or isolated
    # accessible points) carry the -1 sentinel: the face-percolation test
    # counts unique labels shared between opposite faces and declares
    # percolation only when that set has MORE THAN ONE member, which
    # relies on -1 (present on both faces) occupying the set.
    #
    # Memory: root labels and clusters are int32 (node ids are < 2**31 in
    # every supported lattice), and in_edges is scattered in chunks --
    # the naive torch.cat(pair-columns).to(long) allocates a second full
    # int64 copy of a ~2e9-entry bond list (~16 GiB) on the open-
    # material regression case.
    N = nx * ny * nz
    roots = components(N, ij_pairs[:, 0], ij_pairs[:, 1],
                       root_dtype=torch.int32)
    in_edges = torch.zeros(N, dtype=torch.bool, device=ij_pairs.device)
    for _col in (0, 1):
        _c = ij_pairs[:, _col]
        for _s in range(0, _c.numel(), 1 << 26):
            in_edges[_c[_s:_s + (1 << 26)].to(torch.long)] = True
    clusters = torch.where(
        in_edges, roots, torch.full_like(roots, -1)
    ).view(nx, ny, nz)

    # Percolation test: labels shared between opposite faces.
    # X axis
    lower_face = (clusters[0,:,:]).view(-1)
    upper_face = (clusters[-1,:,:]).view(-1)
    percolated_x_clusters = torch.unique(lower_face[torch.isin(lower_face, upper_face)])
    if len(percolated_x_clusters) > 1:
        perc_in_x = True
    else:
        perc_in_x = False

    # Y axis
    lower_face = (clusters[:,0,:]).reshape(-1)
    upper_face = (clusters[:,-1,:]).reshape(-1)
    percolated_y_clusters = torch.unique(lower_face[torch.isin(lower_face, upper_face)])
    if len(percolated_y_clusters) > 1:
        perc_in_y = True
    else:
        perc_in_y = False

    # Z axis
    lower_face = (clusters[:,:,0]).view(-1)
    upper_face = (clusters[:,:,-1]).view(-1)
    percolated_z_clusters = torch.unique(lower_face[torch.isin(lower_face, upper_face)])
    if len(percolated_z_clusters) > 1:
        perc_in_z = True
    else:
        perc_in_z = False


    # Accessible / inaccessible masks.
    percolated_clusters = torch.unique(
                                        torch.concatenate([percolated_x_clusters,
                                                           percolated_y_clusters,
                                                           percolated_z_clusters])
                                      )
    # drop -1 (i.e., occupied spaces)
    mask = (percolated_clusters != -1)
    percolated_clusters = percolated_clusters[mask]

    clusters = clusters.view(-1)
    mask = torch.isin(clusters, percolated_clusters)

    # define 1 to be "is percolated"
    clusters[mask] = 1

    #define 0 to be "is not percolated"
    clusters[~mask] = 0

    # Boolean masks (~4x less memory than int64 labels).
    clusters = clusters.to(torch.bool)

  
    return clusters, perc_in_x, perc_in_y, perc_in_z

def he_pore_volume(
    he_lj_energy: torch.Tensor,
    he_access: torch.Tensor,
    volume
):

    """Helium-accessible pore volume from the soft Boltzmann
        accessibility field.
    """

    NGRID = he_access.numel()
    
    access_he_pore_volume = (
        volume
        * torch.exp(-4.0 * he_lj_energy[he_access] / 298.0).sum()
        / NGRID
    )

    return access_he_pore_volume
def geo_volume(geo_access, volume):

    """Geometric pore volume from the count of accessible voxels.
    """

    NGRID=geo_access.numel()
    nz_geo_access=geo_access[geo_access>0]
    nz_geo_access_gridpoints=nz_geo_access.numel()
    geo_access_volume=volume*nz_geo_access_gridpoints/NGRID
    return geo_access_volume
