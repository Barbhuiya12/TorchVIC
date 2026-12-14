"""The flood engine refuses step parameters that stop its clock.

The step is dt = min(max_dt, cfl dx / sqrt(g h)) and an interval ends when
the summed dt reaches T. With max_dt or cfl <= 0, or NaN, dt is zero or NaN,
the clock never advances and `run` never returns; the checks are made when
the engine is built, so a mistyped value raises instead of hanging a run.
max_hflow = inf is the "no cap" value and is accepted: it reproduces the
default bit for bit, in all three schemes.
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from torchvic.flood import FloodEngine                    # noqa: E402

N, DX = 5, 30.0


def _dem():
    return np.zeros((N, N)) + 0.01 * np.arange(N)[None, :]


def _engine(**kw):
    return FloodEngine(_dem(), DX, 0.03, device='cpu', **kw)


NAN, INF = float('nan'), float('inf')


@pytest.mark.parametrize('kw', [
    dict(max_dt=0.0), dict(max_dt=-1.0), dict(max_dt=NAN), dict(max_dt=INF),
    dict(cfl=0.0), dict(cfl=-0.7), dict(cfl=NAN), dict(cfl=INF),
    dict(depth_thresh=-1e-3), dict(depth_thresh=NAN),
    dict(max_hflow=0.0), dict(max_hflow=-1.0), dict(max_hflow=-INF),
    dict(max_hflow=NAN),
    dict(g=0.0), dict(g=-9.81), dict(g=NAN),
    dict(theta=-0.1), dict(theta=1.5), dict(theta=NAN),
])
def test_engine_refuses_bad_step_parameter(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        _engine(**kw)


@pytest.mark.parametrize('dx', [0.0, -30.0, NAN, INF])
def test_engine_refuses_bad_cell_size(dx):
    with pytest.raises(ValueError, match='dx'):
        FloodEngine(_dem(), dx, 0.03, device='cpu')


@pytest.mark.parametrize('T', [NAN, INF])
def test_run_refuses_a_non_finite_interval(T):
    e = _engine()

    def _never(*a, **k):
        raise AssertionError('the step loop was entered')
    e._run_block = _never
    with pytest.raises(ValueError, match='T must be'):
        e.run(T, runoff=np.ones((N, N)))


@pytest.mark.parametrize('scheme', ['torchvic', 'lisflood_gpu',
                                    'lisflood_cpu'])
def test_depth_threshold_zero_still_runs(scheme):
    """depth_thresh = 0 is legal: the interval ends at T, state finite."""
    e = _engine(scheme=scheme, free_edges={'E': 1e-3}, depth_thresh=0.0)
    res = e.run(100.0, runoff=np.ones((N, N)))
    assert res['ledger']['t_end'] >= 100.0 * (1 - 1e-12)
    assert bool(torch.isfinite(res['depth']).all())


@pytest.mark.parametrize('scheme', ['torchvic', 'lisflood_gpu',
                                    'lisflood_cpu'])
def test_unbounded_max_hflow_equals_the_default(scheme):
    """max_hflow = inf is no cap: with the flow depth below the default
    cap (10 m) the depths are bit for bit those of the default engine."""
    runs = []
    for kw in (dict(), dict(max_hflow=INF)):
        e = _engine(scheme=scheme, free_edges={'E': 1e-3}, **kw)
        for _ in range(2):
            res = e.run(100.0, runoff=np.full((N, N), 50.0))
        assert bool(torch.isfinite(res['depth']).all())
        runs.append(res)
    assert float(runs[0]['depth'].max()) < 10.0
    assert torch.equal(runs[0]['depth'], runs[1]['depth'])
    assert torch.equal(runs[0]['max_depth'], runs[1]['max_depth'])
    assert runs[0]['ledger']['steps'] == runs[1]['ledger']['steps']


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('scheme', ['torchvic', 'lisflood_gpu'])
def test_unbounded_max_hflow_equals_the_default_on_gpu(scheme):
    """The same on a CUDA device (the fused step kernels take the cap as a
    float32 scalar): inf must leave the depths as they are with the default."""
    out = []
    for kw in (dict(), dict(max_hflow=INF)):
        e = FloodEngine(_dem(), DX, 0.03, device='cuda', scheme=scheme,
                        free_edges={'E': 1e-3}, **kw)
        for _ in range(2):
            res = e.run(100.0, runoff=np.full((N, N), 50.0))
        assert bool(torch.isfinite(res['depth']).all())
        out.append(res['depth'].clone())
    assert torch.equal(out[0], out[1])


@pytest.mark.parametrize('theta', [0.0, 0.7, 1.0])
def test_theta_edge_values_still_run(theta):
    e = _engine(free_edges={'E': 1e-3}, theta=theta)
    res = e.run(100.0, runoff=np.ones((N, N)))
    assert res['ledger']['t_end'] >= 100.0 * (1 - 1e-12)
    assert bool(torch.isfinite(res['depth']).all())


def test_connector_config_with_zero_max_dt_raises():
    """`flood: {max_dt: 0}` in a coupled configuration raises when the
    engine is built (initialize), before any interval is run."""
    pytest.importorskip('pandas')
    pytest.importorskip('netCDF4')
    from torchvic.coupling.connector import Context
    from test_coupling_flood import _flood
    f = _flood(dem=np.full((N, N), 10.0), backend='engine', max_dt=0.0)
    with pytest.raises(ValueError, match='max_dt'):
        f.initialize(Context(t=0.0, device='cpu', dtype=torch.float64))
