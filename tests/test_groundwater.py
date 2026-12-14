"""Groundwater engine: analytic solutions, conservation, dry cells, restart,
device and CUDA-graph agreement (no MODFLOW 6 needed)."""
import numpy as np
import pytest
import torch

import groundwater_cases as gc
from torchvic.groundwater import Grid, GroundwaterModel, \
    GroundwaterNotConverged

TIGHT = dict(outer_dvclose=1e-10, inner_dvclose=1e-11, inner_rclose=1e-8)


def _line(ncol=21, dx=100.0, **kw):
    g = Grid.dis(1, 1, ncol, dx, 50.0, 10.0, [-90.0])
    return g, GroundwaterModel(g, k11=5.0, strt=0.0, **TIGHT, **kw)


def test_confined_linear_and_parabolic_steady():
    # CHD at both ends; without recharge the head is linear, with uniform
    # recharge it is the parabola h = hl + (hr-hl) x/L + R x (L-x) / (2 K b),
    # which the central difference reproduces exactly at cell centres.
    for rch in (0.0, 1e-3):
        g, m = _line()
        m.set_chd(([0, 0], [0, 0], [0, 20]), [10.0, 4.0])
        m.set_recharge(rch)
        m.step(1.0, steady=True)
        x = np.arange(21) * 100.0
        L = x[-1]
        T = 5.0 * 100.0
        h = 10.0 + (4.0 - 10.0) * x / L + rch * x * (L - x) / (2 * T)
        assert np.max(np.abs(m.h[0, 0].numpy() - h)) < 1e-8


def test_unconfined_dupuit_steady():
    # Dupuit: h^2 = hl^2 + (hr^2-hl^2) x/L + R x (L-x)/K, discretely only
    # approximate (harmonic transmissivity); check to 1 cm on a fine line.
    g = Grid.dis(1, 1, 201, 10.0, 1.0, 100.0, [0.0])
    m = GroundwaterModel(g, k11=10.0, icelltype=1, strt=20.0, **TIGHT)
    m.set_chd(([0, 0], [0, 0], [0, 200]), [20.0, 15.0])
    m.set_recharge(1e-3)
    m.step(1.0, steady=True)
    x = np.arange(201) * 10.0
    L = x[-1]
    h = np.sqrt(20.0 ** 2 + (15.0 ** 2 - 20.0 ** 2) * x / L
                + 1e-3 * x * (L - x) / 10.0)
    assert np.max(np.abs(m.h[0, 0].numpy() - h)) < 1e-2


def _closed(**kw):
    g = Grid.dis(2, 12, 15, 250.0, 200.0, 40.0, [10.0, -30.0])
    m = GroundwaterModel(g, k11=[8.0, 3.0], k33=[0.8, 0.3], icelltype=[1, 0],
                         ss=1e-5, sy=0.15, strt=25.0, variablecv=True,
                         **TIGHT, **kw)
    m.set_recharge(2e-3)
    m.set_wells(([1, 0], [5, 8], [6, 3]), [-4e3, -1e3], auto_flow_reduce=0.1)
    m.set_rivers(([0] * 3, [2, 3, 4], [10, 10, 10]), 24.0, 2e3, 20.0)
    return g, m


def test_conservation_closed_domain():
    g, m = _closed()
    area = torch.as_tensor(g.area)
    for _ in range(5):
        h0 = m.h.clone()
        r = m.step(1.0)
        rates = r.rates()
        net_bnd = sum(a - b for k, (a, b) in rates.items()
                      if not k.startswith('STO'))
        sto = sum(a - b for k, (a, b) in rates.items() if k.startswith('STO'))
        assert abs(net_bnd + sto) < 1e-9 * rates['RCH'][0]
        # storage rates agree with the head change: Sy in layer 1 (water
        # table inside the cell), Ss*b in confined layer 2
        dsy = -(m.h[0] - h0[0]) * 0.15 * area
        dss = -(m.h[1] - h0[1]) * 1e-5 * m.thk[1] * area
        assert torch.allclose(r.flows['STO-SY'][0], dsy, rtol=1e-12,
                              atol=1e-9)
        assert torch.allclose(r.flows['STO-SS'][1], dss, rtol=1e-12,
                              atol=1e-9)
        assert abs(r.discrepancy()[1]) < 1e-8


def test_dry_cell_and_auto_flow_reduce():
    g = Grid.dis(1, 3, 3, 100.0, 100.0, 10.0, [0.0])
    m = GroundwaterModel(g, k11=1e-3, icelltype=1, sy=0.1, strt=1.0, **TIGHT)
    m.set_wells(([0], [1], [1]), [-500.0], auto_flow_reduce=0.1)
    for _ in range(10):
        r = m.step(1.0)
    q = r.rates()['WEL'][1]
    assert 0.0 < q < 500.0                   # reduced, not cut off
    m2 = GroundwaterModel(g, k11=1e-3, icelltype=1, sy=0.1, strt=1.0, **TIGHT)
    m2.set_wells(([0], [1], [1]), [-2000.0])
    m2.step(1.0)
    assert int(m2.ibound[0, 1, 1]) == 0      # went dry, stays dry
    r = m2.step(1.0)
    assert r.rates()['WEL'] == (0.0, 0.0)
    assert float(m2.h[0, 1, 1]) == -1e30


def test_restart_bit_identical(tmp_path):
    g, a = _closed()
    for _ in range(6):
        a.step(1.0)
    g, b = _closed()
    for _ in range(3):
        b.step(1.0)
    b.save(tmp_path / 'gw.pt')
    g, c = _closed()
    c.load(tmp_path / 'gw.pt')
    for _ in range(3):
        c.step(1.0)
    assert torch.equal(a.h, c.h) and torch.equal(a.ibound, c.ibound)


def test_nonconvergence_is_transactional():
    g, m = _closed(outer_maximum=1)
    h0 = m.h.clone()
    with pytest.raises(GroundwaterNotConverged):
        m.step(1.0)
    assert torch.equal(m.h, h0) and m.kstp == 0


def test_outer_failure_keeps_the_inner_length():
    # outer_maximum=2 stops the Picard iteration before it closes, but every
    # inner (PCG) solve closed within its k_in iterations: longer inner
    # solves cannot help, so k_in stays and the next step costs what a
    # fresh model's step costs
    g, m = _closed(outer_maximum=2)
    k0 = m.k_in
    with pytest.raises(GroundwaterNotConverged):
        m.step(1.0)
    assert m.k_in == k0
    m.outer_maximum = 100
    r = m.step(1.0)
    g, f = _closed()
    q = f.step(1.0)
    assert r.converged and r.inner_iterations == q.inner_iterations
    assert torch.equal(m.h, f.h)


def test_open_inner_solves_still_lengthen():
    # k_in = 2 PCG iterations never close the inner solve: the step fails
    # in 10 outer iterations, is retried with 8x longer inner solves and
    # keeps them
    g, m = _closed(inner_per_outer=2, outer_maximum=10)
    r = m.step(1.0)
    assert r.converged and m.k_in == 16


def test_failed_step_with_closed_inner_solves_is_one_solve():
    g, m = _closed(outer_maximum=2)
    k0 = m.k_in
    r = m.step(1.0, allow_nonconvergence=True)
    assert not r.converged and r.outer_iterations == 2
    assert m.k_in == k0 and r.inner_iterations == 2 * k0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
@pytest.mark.parametrize('graph', [False, True])
def test_gpu_outer_failure_keeps_the_inner_length(graph):
    # chunks of 4 outer iterations run past outer_maximum as masked
    # no-ops: only the 2 active outer iterations may be counted
    g, m = _closed(device='cuda', cuda_graph=graph, outer_maximum=2,
                   inner_per_outer=50)
    r = m.step(1.0, allow_nonconvergence=True)
    assert not r.converged and r.outer_iterations == 2
    assert m.k_in == 50 and r.inner_iterations == 100
    assert m._n_open == 0


def test_preconditioners_agree():
    g, a = _closed(precond='jacobi')
    g, b = _closed(precond='rbgs')
    for _ in range(3):
        a.step(1.0)
        b.step(1.0)
    assert float((a.h - b.h).abs().max()) < 1e-8


def test_latlon_geometry_and_disu():
    lat = 20.0 + 0.0625 * np.arange(4)
    lon = 75.0 + 0.0625 * np.arange(5)
    g = Grid.latlon(lat, lon, 100.0, np.full((4, 5), 0.0))
    # spherical area equals the sum of a fine-latitude integral
    R = 6.37122e6
    d = np.deg2rad(0.0625)
    assert np.allclose(g.area[:, 0], R * R * d * (
        np.sin(np.deg2rad(lat) + d / 2) - np.sin(np.deg2rad(lat) - d / 2)))
    u = g.disu_arrays()
    assert u['iac'].sum() == u['ja'].size
    # every connection appears in both directions with the same width
    start = np.r_[0, np.cumsum(u['iac'])[:-1]]
    pairs = {}
    for n in range(len(u['iac'])):
        for p in range(start[n] + 1, start[n] + u['iac'][n]):
            pairs[(n, u['ja'][p])] = u['hwva'][p]
    for (n, m), w in pairs.items():
        assert pairs[(m, n)] == w


# ---------------------------------------------------------------------------
# aquifer data: non-finite and non-physical values are refused on active cells
# (named field and cell) and ignored on inactive cells, as MODFLOW 6 does
def _fields(nlay=1, nr=4, nc=4):
    botm = np.stack([np.full((nr, nc), 10.0 * (nlay - k - 1))
                     for k in range(nlay)])
    return dict(k=np.full((nlay, nr, nc), 2.0),
                sy=np.full((nlay, nr, nc), 0.1),
                ss=np.full((nlay, nr, nc), 1e-5),
                top=np.full((nr, nc), 10.0 * nlay), botm=botm)


def _build(f, idomain=None, icelltype=1, strt=5.0, **kw):
    nlay, nr, nc = f['k'].shape
    g = Grid.dis(nlay, nr, nc, 100.0, 100.0, f['top'], f['botm'],
                 idomain=idomain)
    return GroundwaterModel(g, k11=f['k'], icelltype=icelltype, sy=f['sy'],
                            ss=f['ss'], strt=strt, **kw)


@pytest.mark.parametrize('field,cell', [('k', (0, 1, 2)), ('sy', (0, 3, 0)),
                                        ('ss', (0, 2, 2))])
def test_nonfinite_parameter_on_an_active_cell_is_refused(field, cell):
    f = _fields()
    f[field][cell] = np.nan
    with pytest.raises(ValueError) as e:
        _build(f)
    msg = str(e.value)
    assert field in msg and 'not finite' in msg
    assert str(cell) in msg                       # (layer, row, col)


def test_nonfinite_geometry_on_an_active_cell_is_refused():
    f = _fields()
    f['botm'][0, 1, 1] = np.nan
    with pytest.raises(ValueError, match='bottom.*not finite'):
        _build(f)
    f = _fields()
    f['top'][2, 3] = np.nan
    with pytest.raises(ValueError, match='top.*not finite'):
        _build(f)


def test_nonfinite_start_head_on_an_active_cell_is_refused():
    f = _fields()
    strt = np.full((1, 4, 4), 5.0)
    strt[0, 2, 1] = np.nan
    with pytest.raises(ValueError, match='strt.*not finite'):
        _build(f, strt=strt)


@pytest.mark.parametrize('field,value,word', [('k', -1.0, 'k11'),
                                              ('ss', -1e-5, 'ss'),
                                              ('sy', 1.5, 'sy'),
                                              ('sy', -0.1, 'sy')])
def test_nonphysical_parameter_on_an_active_cell_is_refused(field, value,
                                                            word):
    f = _fields()
    f[field][0, 0, 3] = value
    with pytest.raises(ValueError, match=word):
        _build(f)


def test_thickness_of_an_active_convertible_cell_must_be_positive():
    f = _fields()
    f['botm'][0, 2, 2] = 10.0                     # zero thickness
    with pytest.raises(ValueError, match='thickness'):
        _build(f)
    f['botm'][0, 2, 2] = 12.0                     # negative thickness
    with pytest.raises(ValueError, match='thickness'):
        _build(f, icelltype=0)
    # a zero-thickness confined cell is a hole, not an error
    f['botm'][0, 2, 2] = 10.0
    _build(f, icelltype=0)


def test_nan_in_the_dry_inactive_column_of_a_multilayer_grid_is_ignored():
    # idomain 0 outside a mask, with NaN stored there: the active cells must
    # solve exactly as if the inactive column held finite data
    def run(nan):
        f = _fields(nlay=2, nr=3, nc=3)
        idom = np.ones((2, 3, 3), int)
        idom[:, 1, 1] = 0
        if nan:
            f['botm'][:, 1, 1] = np.nan
            f['k'][:, 1, 1] = np.nan
            f['sy'][:, 1, 1] = np.nan
            f['ss'][:, 1, 1] = np.nan
            f['top'][1, 1] = np.nan
        m = _build(f, idomain=idom, icelltype=[1, 0], strt=15.0)
        m.set_recharge(1e-3)
        r = m.step(1.0)
        return r, m.h[m.ibound > 0].clone()
    r0, h0 = run(False)
    r1, h1 = run(True)
    assert r0.converged and r1.converged
    assert torch.isfinite(h1).all()
    assert torch.equal(h0, h1)


def test_nonfinite_data_of_an_inactive_cell_does_not_touch_the_active_ones():
    # a single layer: an inactive cell with NaN k/sy has no conductance to
    # its neighbours and the rest of the grid is unchanged
    def run(nan):
        f = _fields(nr=3, nc=5)
        idom = np.ones((1, 3, 5), int)
        idom[0, 1, 2] = 0
        if nan:
            f['k'][0, 1, 2] = np.nan
            f['sy'][0, 1, 2] = np.nan
        m = _build(f, idomain=idom, strt=7.0)
        m.set_recharge(1e-3)
        m.step(1.0)
        return m.h[m.ibound > 0].clone()
    assert torch.equal(run(False), run(True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
def test_gpu_matches_cpu_and_graph_matches_eager():
    out = {}
    for dev, graph in (('cpu', False), ('cuda', False), ('cuda', True)):
        g, m = _closed(device=dev, cuda_graph=graph)
        for _ in range(4):
            m.step(1.0)
        out[(dev, graph)] = m.h.cpu()
    assert float((out[('cpu', False)] - out[('cuda', False)]).abs().max()) \
        < 1e-9
    assert torch.equal(out[('cuda', False)], out[('cuda', True)])


# The solver closure (outer_dvclose m, inner_dvclose m, inner_rclose m3 d-1)
# differs by use; docs/connectors/groundwater.md lists the sets below.
DOCUMENTED_CLOSURES = dict(
    engine=(1e-6, 1e-8, 1e-3),
    connector=(1e-8, 1e-9, 1e-2),
    tested=(1e-9, 1e-10, 1e-2),
    vicwur3=(1e-9, 1e-10, 1e-6))


def test_documented_closure_sets_are_the_ones_in_the_code():
    # the engine's defaults (its signature), what the lumped connector builds
    # its model with, the closure of the lat/lon comparison with MODFLOW 6
    # and the vicwur3 profile's literal
    sets = gc.closure_sets()
    for name, want in DOCUMENTED_CLOSURES.items():
        assert tuple(sets[name][k] for k in gc.CLOSURE_KEYS) == want, name
    # the connector's `solver` option replaces single values, not the set
    import types

    from torchvic.coupling.connectors.groundwater import GroundwaterConnector
    ctx = types.SimpleNamespace(device='cpu', base_dir='.', log=None,
                                say=lambda *a, **k: None)
    lat, lon = np.meshgrid(40.0 + 0.25 * np.arange(2),
                           -100.0 + 0.25 * np.arange(3), indexing='ij')
    conn = GroundwaterConnector(
        domain=dict(lat=lat.ravel(), lon=lon.ravel(), area=np.full(6, 25.0e6),
                    frac=np.ones(6)),
        solver=dict(inner_rclose=1e-4))
    conn.initialize(ctx)
    assert (conn.model.outer_dvclose, conn.model.inner_dvclose,
            conn.model.inner_rclose) == (1e-8, 1e-9, 1e-4)


def test_closure_sets_in_use_give_the_same_latlon_heads():
    # the lat/lon case of the MODFLOW 6 comparison (30 daily steps, one
    # aquifer cell per VIC cell) under every closure in use: the heads agree
    # to 1e-9 m, so the closure is not what limits the agreement with
    # MODFLOW 6 there
    heads = {}
    for name, closure in gc.closure_sets().items():
        c = gc.latlon()
        h, _, _ = gc.run_engine(c, gc.build_engine(c, device='cpu',
                                                   **closure))
        heads[name] = h
    ref = heads['vicwur3']
    assert np.isfinite(ref).any()
    for name, h in heads.items():
        assert h.shape == ref.shape, name
        assert np.array_equal(np.isnan(h), np.isnan(ref)), name
        assert np.nanmax(np.abs(h - ref)) <= 1e-9, name


def test_latlon_single_row_column_and_cell_take_the_step_from_resolution():
    # one row, one column or one cell has no neighbour to give the spacing:
    # the step comes from `resolution` and the geometry equals the matching
    # slice of a larger grid with that step
    step = 0.25
    lat_f = 20.0 + step * np.arange(4)
    lon_f = 75.0 + step * np.arange(4)
    big = Grid.latlon(lat_f, lon_f, 100.0, np.zeros((4, 4)))
    row = Grid.latlon(lat_f[1:2], lon_f, 100.0, np.zeros((1, 4)),
                      resolution=step)
    col = Grid.latlon(lat_f, lon_f[2:3], 100.0, np.zeros((4, 1)),
                      resolution=step)
    one = Grid.latlon(lat_f[1:2], lon_f[2:3], 100.0, np.zeros((1, 1)),
                      resolution=step)
    assert row.shape == (1, 1, 4) and col.shape == (1, 4, 1)
    assert one.shape == (1, 1, 1)
    assert np.allclose(row.area, big.area[1:2, :])
    assert np.allclose(row.clx1, big.clx1[1:2, :])
    assert np.allclose(row.wx, big.wx[1:2, :])
    assert row.cly1.shape == (0, 4) and row.wy.shape == (0, 4)
    assert np.allclose(col.area, big.area[:, 2:3])
    assert np.allclose(col.cly1, big.cly1[:, 2:3])
    assert np.allclose(col.wy, big.wy[:, 2:3])
    assert col.clx1.shape == (4, 0) and col.wx.shape == (4, 0)
    assert np.allclose(one.area, big.area[1:2, 2:3])
    u = row.disu_arrays()
    assert u['iac'].sum() == u['ja'].size
    # an axis with several points keeps its own spacing; a pair gives the
    # latitude and longitude step separately
    pair = Grid.latlon(lat_f[1:2], lon_f, 100.0, np.zeros((1, 4)),
                       resolution=(step, 0.5))
    assert np.allclose(pair.area, big.area[1:2, :])


def test_latlon_single_point_axis_without_resolution_is_a_clear_error():
    with pytest.raises(ValueError, match='resolution'):
        Grid.latlon(np.array([20.0]), 75.0 + 0.25 * np.arange(4), 100.0,
                    np.zeros((1, 4)))
    with pytest.raises(ValueError, match='resolution'):
        Grid.latlon(20.0 + 0.25 * np.arange(4), np.array([75.0]), 100.0,
                    np.zeros((4, 1)), resolution=0.0)


# ---------------------------------------------------------------- cell ids
def _grid34(idomain=None):
    return Grid.dis(1, 3, 4, 100.0, 100.0, 10.0, [0.0], idomain=idomain)


_SETTERS = {
    'WEL': lambda m, c: m.set_wells(c, [-100.0]),
    'RIV': lambda m, c: m.set_rivers(c, 6.0, 1e3, 2.0),
    'DRN': lambda m, c: m.set_drains(c, 6.0, 1e3),
    'GHB': lambda m, c: m.set_ghb(c, 6.0, 1e3),
    'CHD': lambda m, c: m.set_chd(c, [9.0]),
}


@pytest.mark.parametrize('name', sorted(_SETTERS))
@pytest.mark.parametrize('cell', [
    ([0], [0], [4]),             # column == ncol
    ([0], [0], [-1]),            # negative column (Python wrap-around)
    ([0], [3], [0]),             # row == nrow
    ([0], [-1], [0]),
    ([1], [0], [0]),             # layer == nlay
    ([-1], [0], [0]),
], ids=['col-high', 'col-neg', 'row-high', 'row-neg', 'lay-high', 'lay-neg'])
def test_cell_index_outside_grid_is_rejected(name, cell):
    # MODFLOW 6 stops with a cell-id error; an index outside (nlay, nrow,
    # ncol) must not wrap onto another cell of the flat node numbering.
    m = GroundwaterModel(_grid34(), k11=1.0, icelltype=1, sy=0.1, strt=5.0)
    with pytest.raises(ValueError, match='outside the grid'):
        _SETTERS[name](m, cell)
    assert m.chd is None and not m.lists
    assert (m.ibound > 0).all()


@pytest.mark.parametrize('nodes', [[12], [-1], np.array([0, 12])])
def test_flat_node_outside_grid_is_rejected(nodes):
    m = GroundwaterModel(_grid34(), k11=1.0, icelltype=1, sy=0.1, strt=5.0)
    with pytest.raises(ValueError, match='outside the grid'):
        m.set_wells(nodes, [-100.0] * len(nodes))


def test_three_flat_nodes_are_not_one_cell():
    # a list of exactly three node numbers used to be read as one (k, i, j)
    m = GroundwaterModel(_grid34(), k11=1.0, icelltype=1, sy=0.1, strt=5.0)
    with pytest.raises(ValueError, match='ambiguous'):
        m.set_wells([1, 2, 3], [-100.0] * 3)
    # an array of node numbers is unambiguous and a tuple is one cell
    m.set_wells(np.array([1, 2, 3]), [-100.0] * 3)
    assert m.lists['WEL']['nodes'].tolist() == [1, 2, 3]
    m.set_wells((0, 2, 1), [-100.0])
    assert m.lists['WEL']['nodes'].tolist() == [9]
    # a list of three index arrays is still (k, i, j)
    m.set_wells([[0, 0], [1, 2], [3, 0]], [-1.0, -1.0])
    assert m.lists['WEL']['nodes'].tolist() == [7, 8]


def test_chd_on_inactive_cell_is_rejected():
    # the cell is outside the domain (idomain 0): a CHD there used to set
    # ibound -1 and drive the four active cells with head 9
    idom = np.ones((1, 1, 5), int)
    idom[0, 0, 4] = 0
    g = Grid.dis(1, 1, 5, 100.0, 50.0, 10.0, [0.0], idomain=idom)
    m = GroundwaterModel(g, k11=5.0, icelltype=0, strt=5.0, **TIGHT)
    m.set_chd(([0], [0], [0]), [5.0])
    ib = m.ibound.clone()
    with pytest.raises(ValueError, match='inactive'):
        m.set_chd(([0], [0], [4]), [9.0])
    # the rejected call leaves the previous constant-head set in place
    assert torch.equal(m.ibound, ib)
    assert m.chd['nodes'].tolist() == [0]
    assert m.ibound.flatten().tolist() == [-1, 1, 1, 1, 0]
    m.step(1.0, steady=True)
    assert float(m.h[0, 0, 3]) == pytest.approx(5.0, abs=1e-9)


@pytest.mark.parametrize('name', ['WEL', 'RIV', 'DRN', 'GHB'])
def test_list_on_inactive_cell_warns_and_is_inert(name):
    idom = np.ones((1, 3, 4), int)
    idom[0, 1, 1] = 0
    m = GroundwaterModel(_grid34(idom), k11=1.0, icelltype=0, strt=5.0,
                         **TIGHT)
    with pytest.warns(UserWarning, match='inactive'):
        _SETTERS[name](m, ([0], [1], [1]))
    r = m.step(1.0)
    assert r.rates()[name] == (0.0, 0.0)


def test_package_doc_claims_only_shipped_backends():
    # The engine is a PyTorch re-implementation; MODFLOW 6 is used only
    # offline to produce reference results, so no in-process backend is
    # advertised and no backend option exists.
    import inspect
    import torchvic.groundwater as gw
    doc = (gw.__doc__ or '').lower()
    assert 'mf6' not in doc
    assert 'in-process' not in doc
    assert 'backend' not in doc
    assert 'backend' not in inspect.signature(GroundwaterModel).parameters
