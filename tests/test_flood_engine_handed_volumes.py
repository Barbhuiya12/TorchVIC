"""The engine flood connector's balance books what the engine added; what the
runtime handed over must be the same volume, to the rounding of the engine's
working precision, and water the engine does not take is refused."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('pandas')
pytest.importorskip('netCDF4')

from torchvic.coupling import StepRejected, TorchVIC, registry    # noqa: E402
from torchvic.coupling.connector import (resolve_problems,       # noqa: E402
                                         Context)
from test_coupling_flood import N, DX, Source, _flood             # noqa: E402

# relative size of the difference between the handed and the added volume
# that the engine's working precision allows in these cases
REL = dict(float64=1e-9, float32=1e-6)


def _compute(f, V, Vp, dt=60.0):
    ctx = Context(t=0.0, device='cpu', dtype=torch.float64)
    f.initialize(ctx)
    inp = dict(runoff=torch.as_tensor(V, dtype=torch.float64))
    if Vp is not None:
        inp['inflow'] = torch.as_tensor(Vp, dtype=torch.float64)
    p = f.compute(inp, ctx, dt)
    return p, resolve_problems(f.validate(p, ctx))


@pytest.mark.parametrize('dt', [60.0, 300.0, 3600.0, 86400.0])
@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_handed_volumes_equal_the_engines_sources(dtype, dt):
    """Rain on one cell and inflow at one point: the engine adds what was
    handed over (float32 books the rates it stored, which differ from the
    handed volume by float32 rounding) and validate accepts it."""
    V = np.zeros(N * N)
    V[2 * N + 20] = 50.0
    f = _flood(dem=np.full((N, N), 10.0), inflow_points=[(N - 3, 4)],
               backend='engine', dtype=dtype)
    p, problems = _compute(f, V, np.array([300.0]), dt=dt)
    assert problems == []
    assert abs(p.info['added_rain'] - 50.0) < REL[dtype] * 50.0
    assert abs(p.info['added_inflow'] - 300.0) < REL[dtype] * 300.0


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_an_inflow_the_engine_drops_is_refused(dtype):
    """No inflow_points: the engine adds no inflow, the handed 300 m3 would
    vanish with a balance that still closes. (Through the runtime a
    connection to an inflow the connector does not declare is refused at
    setup, so this is a direct compute() call.)"""
    V = np.zeros(N * N)
    V[2 * N + 20] = 50.0
    f = _flood(dem=np.full((N, N), 10.0), backend='engine', dtype=dtype)
    p, problems = _compute(f, V, np.array([300.0]))
    assert any('inflow handed over 300' in x and 'no inflow_points' in x
               for x in problems), problems
    assert not any('rain handed over' in x for x in problems), problems


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_rain_on_a_nodata_cell_is_refused(dtype):
    """Uniform runoff on a DEM with one nodata cell: the engine takes no rain
    there, the water would vanish with a balance that still closes."""
    dem = np.full((N, N), 10.0)
    dem[5, 5] = -9999.0
    f = _flood(dem=dem, backend='engine', dtype=dtype)
    p, problems = _compute(f, np.full(N * N, 1.0), None, dt=200.0)
    assert abs(p.info['I_rain'] - N * N) < 1e-9
    assert abs(p.info['added_rain'] - (N * N - 1)) < 1e-4
    assert len(problems) == 1, problems
    assert 'rain handed over 576 m3 but the engine added 57' in problems[0]
    assert 'nodata cells of the DEM take no rain: 1)' in problems[0]


def test_no_rain_on_the_nodata_cell_is_accepted():
    """The same DEM with the runoff of the nodata cell at zero: nothing is
    dropped."""
    dem = np.full((N, N), 10.0)
    dem[5, 5] = -9999.0
    V = np.full(N * N, 1.0)
    V[5 * N + 5] = 0.0
    f = _flood(dem=dem, backend='engine')
    p, problems = _compute(f, V, None, dt=200.0)
    assert problems == []
    assert abs(p.info['added_rain'] - p.info['I_rain']) < 1e-9


def _runtime_cfg(tmp_path, dem, dtype, interval_s=3600.0, intervals=2):
    """A source and the engine flood connector, `intervals` exchange
    intervals of `interval_s` seconds each. The interval is short because
    the engine's cost is its step count, which grows with the interval (the
    engine treats a nodata cell as an unmasked pit, so a one-day interval
    on a 16 x 16 grid with one takes over a minute on a CPU); the one-day
    interval is covered by the direct compute tests above."""
    n = dem.shape[0]
    pairs = [[0, r * n + c, 1.0 / (n * n)]
             for r in range(n) for c in range(n)]
    return dict(
        run=dict(device='cpu', log=False,
                 duration_days=intervals * interval_s / 86400.0),
        modules=dict(
            vic=dict(connector='src', interval_s=interval_s),
            flood=dict(connector='flood', dem=dem, dx=DX, backend='engine',
                       dtype=dtype, workdir=str(tmp_path),
                       interval_s=interval_s)),
        connections=[{'from': 'vic.runoff', 'to': 'flood.runoff',
                      'mapping': 'to_flood'}],
        mappings=dict(to_flood=dict(source='vic_cells', target='flood_cells',
                                    pairs=pairs)))


def test_float32_runs_through_the_runtime(tmp_path):
    """A float32 engine through the runtime: every step passes validate."""
    mm, area = np.array([7.0]), np.array([4.1e6])
    registry.register('src', lambda **k: Source(mm, area, **k), 'test',
                      replace=True)
    try:
        m = TorchVIC.from_dict(
            _runtime_cfg(tmp_path, np.full((16, 16), 20.0), 'float32'))
        m.initialize()
        m.run()
        exp = float((mm * 1e-3 * area).sum()) * 2          # two intervals
        stored = float(m.connector('flood').depth.sum()) * DX * DX
        assert abs(stored - exp) <= 1e-5 * exp, (stored, exp)
        assert m.ledger.balances and all(r['ok'] for r in m.ledger.balances)
    finally:
        registry.unregister('src')


def test_rain_on_a_nodata_cell_is_refused_through_the_runtime(tmp_path):
    """A mapping that puts runoff on a nodata cell stops the run at that
    step with the volumes in the message."""
    dem = np.full((16, 16), 20.0)
    dem[3, 3] = -9999.0
    mm, area = np.array([7.0]), np.array([4.1e6])
    registry.register('src', lambda **k: Source(mm, area, **k), 'test',
                      replace=True)
    try:
        m = TorchVIC.from_dict(_runtime_cfg(tmp_path, dem, 'float64'))
        m.initialize()
        with pytest.raises(StepRejected, match='rain handed over'):
            m.run()
    finally:
        registry.unregister('src')


# ---------------------------------------------------------------------------
# two-way mode (hand_over / return_outlets / floodplain losses): the same
# engine run, the same check
# ---------------------------------------------------------------------------
def _two_way_nodata_dem():
    from test_coupling_flood_2way import valley
    z = valley().copy()
    z[0, 0] = -9999.0
    return z


def test_two_way_rain_on_a_nodata_cell_is_refused():
    """The two-way engine path hands the same rain to the same engine: the
    box's runoff mapped onto a hydraulic grid with one nodata cell loses the
    rain on that cell, and the step is rejected with the volumes."""
    from test_coupling_flood_2way import build
    m = build(flood_kw=dict(dem=_two_way_nodata_dem()))
    m.initialize()
    with pytest.raises(StepRejected, match='rain handed over') as ex:
        m.run()
    assert 'nodata cells of the DEM take no rain: 1)' in str(ex.value)
    assert m.connector('flood').totals['rain'] == 0.0


def test_two_way_handed_volumes_equal_the_engines_sources():
    """A two-way run on a DEM without nodata: every interval passes, and
    the engine's added rain and inflow are the volumes handed over."""
    from test_coupling_flood_2way import build, runoff_table
    m = build(table=runoff_table(nt=3, wet=3))
    m.initialize()
    m.run()
    f = m.connector('flood')
    i = f.last
    assert f.n_runs == 3 and i['I_rain'] > 0 and i['I_inflow'] > 0
    assert abs(i['added_rain'] - i['I_rain']) <= 1e-9 * (
        i['I_rain'] + i['I_inflow'] + i['stored0'])
    assert abs(i['added_inflow'] - i['I_inflow']) <= 1e-9 * (
        i['I_rain'] + i['I_inflow'] + i['stored0'])
    assert all(r['ok'] for r in m.ledger.balances)


def _two_way_unmet(cell):
    """A two-way connector with floodplain infiltration whose VIC cell 0 is
    mapped onto hydraulic cell `cell` (row-major) of a DEM with a nodata
    cell at (5, 5); no runoff, 10 m3 of unmet infiltration handed back."""
    dem = np.full((N, N), 10.0)
    dem[5, 5] = -9999.0
    f = _flood(dem=dem, backend='engine', infiltration_mm_day=10.0,
               vic_map=[[0, cell, 1.0]])
    ctx = Context(t=0.0, device='cpu', dtype=torch.float64)
    f.initialize(ctx)
    inp = dict(runoff=torch.zeros(N * N, dtype=torch.float64),
               infiltration_unmet=torch.tensor([10.0],
                                               dtype=torch.float64))
    p = f.compute(inp, ctx, 200.0)
    return p, resolve_problems(f.validate(p, ctx))


def test_two_way_unmet_infiltration_on_a_nodata_cell_is_refused():
    """The infiltration VIC could not hold goes back onto the floodplain as
    rain: on a nodata cell the engine takes none of it."""
    p, problems = _two_way_unmet(5 * N + 5)
    assert abs(p.info['I_rain'] - 10.0) < 1e-12
    assert p.info['added_rain'] == 0.0
    assert any('rain handed over 10 m3 but the engine added 0 m3' in x
               for x in problems), problems


def test_two_way_unmet_infiltration_on_a_wet_cell_is_accepted():
    p, problems = _two_way_unmet(4 * N + 4)
    assert problems == []
    assert abs(p.info['added_rain'] - 10.0) < 1e-9
