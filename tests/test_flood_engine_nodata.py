"""Cells at the DEM nodata value (or without a finite elevation) lie outside
the flood domain: they take no rain, hold no water and pass none, so every
face that touches one is a wall. The same holds for a NaN or infinite DEM
value, on every device."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from torchvic.flood import FloodEngine                     # noqa: E402

DX = 10.0
CUDA = torch.cuda.is_available()


def _hole_dem():
    z = np.full((8, 8), 10.0)
    z[3:5, 3:5] = -9999.0
    return z


def _run(z, dtype=torch.float64, nodata=-9999.0, T=3600.0, rain_mm=2.0,
         **kw):
    eng = FloodEngine(z, DX, 0.03, device='cpu', dtype=dtype, nodata=nodata,
                      **kw)
    runoff = np.full(z.shape, rain_mm * 1e-3 * DX * DX)
    return eng, eng.run(T, runoff=runoff)


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
def test_nodata_cells_hold_no_water(dtype):
    """Closed edges, 2 mm of rain on every cell: all the rain the engine
    books stays on the 60 cells inside the domain, none of it flows into the
    4 nodata cells."""
    eng, res = _run(_hole_dem(), dtype=dtype)
    h = eng.h.numpy().astype(np.float64)
    act = eng.active.numpy()
    assert int(act.sum()) == 60
    led = res['ledger']
    assert led['rain'] == pytest.approx(60 * 2e-3 * DX * DX, rel=1e-6)
    assert led['outflow'] == 0.0
    assert np.all(h[~act] == 0.0)
    # float32 stores each step's depth with its own rounding
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert h[act].sum() * DX * DX == pytest.approx(led['rain'], rel=tol)
    assert np.all(res['max_depth'].numpy().reshape(8, 8)[~act] == 0.0)


def test_nodata_block_acts_as_a_closed_edge():
    """A block of nodata columns on the east side is the same as a closed
    east edge of the narrower grid: the depths agree bit for bit, with water
    moving (a mound that collapses)."""
    ny, nx, k = 6, 5, 4
    zn = np.linspace(2.0, 1.0, nx)[None, :] * np.ones((ny, 1))
    wide = np.concatenate([zn, np.full((ny, k), -9999.0)], axis=1)
    d0 = np.zeros((ny, nx))
    d0[2:4, 3:5] = 0.8
    ref = FloodEngine(zn, DX, 0.03, device='cpu')
    ref.reset(depth=d0)
    eng = FloodEngine(wide, DX, 0.03, device='cpu')
    eng.reset(depth=np.concatenate([d0, np.zeros((ny, k))], axis=1))
    for _ in range(3):
        ref.run(300.0)
        r2 = eng.run(300.0)
    h = eng.h.numpy()
    assert np.array_equal(h[:, :nx], ref.h.numpy())
    assert np.all(h[:, nx:] == 0.0)
    assert r2['ledger']['outflow'] == 0.0
    assert np.abs(ref.h.numpy() - d0).max() > 0.05        # it did move


def test_faces_touching_a_nodata_cell_carry_nothing():
    z = np.full((7, 7), 5.0)
    z[3, 3] = -9999.0
    eng = FloodEngine(z, DX, 0.03, device='cpu')
    d0 = np.zeros((7, 7))
    d0[3, 2] = d0[2, 3] = d0[4, 3] = d0[3, 4] = 1.0   # wet all round
    eng.reset(depth=d0)
    eng.run(600.0)
    assert np.all(eng.h.numpy()[3, 3] == 0.0)
    assert eng.Qx[3, 3] == 0 and eng.Qx[3, 4] == 0
    assert eng.Qy[3, 3] == 0 and eng.Qy[4, 3] == 0
    assert float(eng.h.sum()) * DX * DX == pytest.approx(4 * DX * DX,
                                                         rel=1e-12)


def test_nan_nodata_marks_the_nan_cells():
    """nodata=nan: the cells without an elevation are outside, all the others
    are inside and take rain (they were all taken as outside before)."""
    z = np.full((6, 6), 3.0)
    z[2:4, 2:4] = np.nan
    eng, res = _run(z, nodata=float('nan'))
    assert int(eng.active.sum()) == 32
    assert res['ledger']['rain'] == pytest.approx(32 * 2e-3 * DX * DX,
                                                  rel=1e-12)
    h = eng.h.numpy()
    assert not np.isnan(h).any() and np.all(h[2:4, 2:4] == 0.0)


def test_non_finite_dem_values_are_the_same_as_the_sentinel():
    """NaN and +-inf elevations make a cell outside the domain, whichever
    nodata value is given: the run equals the run of the sentinel DEM."""
    s = _hole_dem()
    n = s.copy()
    n[3, 3] = np.nan
    n[3, 4] = np.inf
    n[4, 3] = -np.inf
    n[4, 4] = np.nan
    es, rs = _run(s)
    en, rn = _run(n)
    assert np.array_equal(es.h.numpy(), en.h.numpy())
    assert rn['ledger']['rain'] == rs['ledger']['rain']
    assert np.array_equal(es.active.numpy(), en.active.numpy())


def test_the_dem_array_of_the_caller_is_not_changed():
    z = _hole_dem()
    z0 = z.copy()
    FloodEngine(z, DX, 0.03, device='cpu')
    assert np.array_equal(z, z0)


def test_free_edge_next_to_nodata_cells_has_no_head_driven_outflow():
    """An open west edge whose inner neighbours are all outside the domain
    has no local water-surface slope to drive an outflow: the water of the
    edge column stays (it used to leave at once against the -9999 m
    neighbours)."""
    z = np.full((5, 5), 5.0)
    z[:, 1] = -9999.0
    eng = FloodEngine(z, DX, 0.03, free_edges={'W': -1.0}, device='cpu')
    d0 = np.zeros((5, 5))
    d0[2, 0] = 1.0
    eng.reset(depth=d0)
    res = eng.run(60.0)
    h = eng.h.numpy()
    assert res['outflow'] == 0.0
    assert np.all(h[:, 1] == 0.0)
    assert h[:, 0].sum() == pytest.approx(1.0, rel=1e-12)
    assert abs(res['ledger']['residual']) < 1e-9


def test_a_nodata_cell_cannot_hold_inflow_or_initial_water():
    z = _hole_dem()
    with pytest.raises(ValueError, match='outside the domain'):
        FloodEngine(z, DX, 0.03, inflow_points=[(3, 3)], device='cpu')
    eng = FloodEngine(z, DX, 0.03, device='cpu')
    d0 = np.zeros((8, 8))
    d0[3, 3] = 0.1
    with pytest.raises(ValueError, match='outside the domain'):
        eng.reset(depth=d0)


def test_a_dem_without_a_cell_inside_is_refused():
    with pytest.raises(ValueError, match='no cell'):
        FloodEngine(np.full((4, 4), -9999.0), DX, 0.03, device='cpu')


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
def test_a_dem_without_nodata_is_unchanged(dtype):
    z = np.random.RandomState(3).rand(7, 9) * 2.0
    eng = FloodEngine(z, DX, 0.03, device='cpu', dtype=dtype)
    assert bool(eng.active.all())
    assert torch.equal(eng.z, torch.as_tensor(z, dtype=dtype))


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason='needs a CUDA device')
@pytest.mark.parametrize('nodata', [-9999.0, float('nan')])
def test_nodata_cells_are_walls_on_the_gpu(nodata):
    """The Triton kernels read the same elevations: no water in the cells
    outside the domain and no NaN, for the sentinel and for a NaN DEM."""
    z = _hole_dem()
    if np.isnan(nodata):
        z[z < -9000] = np.nan
    eng = FloodEngine(z, DX, 0.03, device='cuda', nodata=nodata)
    assert eng.backend == 'triton'
    res = eng.run(3600.0, runoff=np.full(z.shape, 2e-3 * DX * DX))
    h = eng.h.cpu().numpy()
    assert not np.isnan(h).any()
    assert np.all(h[3:5, 3:5] == 0.0)
    assert res['ledger']['outflow'] == 0.0
    assert h.sum() * DX * DX == pytest.approx(res['ledger']['rain'],
                                              rel=1e-12)
