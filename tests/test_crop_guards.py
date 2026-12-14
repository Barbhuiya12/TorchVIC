"""Dry-matter guards of the WOFOST 7.2 port, as in PCSE 6.0.13.

PCSE refuses to run a parameter set whose partitioning tables do not conserve dry matter:
  * Wofost72.initialize: |TDWI - TAGP - TWRT| > 1e-4 raises PartitioningError;
  * Wofost72._check_carbon_balance (every day of a growing crop): |(GASS - MRES -
    (FR + (FL + FS + FO)(1 - FR)) DMI / CVF) / max(1e-4, GASS)| >= 1e-4 raises CarbonBalanceError.
The port raises the same errors, on the same day. The reference case is the Winter_wheat_101 run of
tests/data/crop_pcse (sown 1993-10-25, so the crop emerges on day 19).

The stand-alone engine raises (`balance_check='raise'`, one host read per day). The crop connector
creates its engines with `balance_check='flag'`: the carbon balance travels as a device flag
returned by `validate` and is read with the runtime's other flags, so compute and validate read
nothing on the host; only the initial-biomass check in `start` reads (once per sowing).
"""
import contextlib
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch

from torchvic.coupling import StepRejected, TorchVIC
from torchvic.coupling.connector import Context, resolve_problems
from torchvic.crop import (CarbonBalanceError, CropParams, Drivers, PartitioningError, Wofost72)
from torchvic.crop.run import simulate
from torchvic.crop.wofost72 import BALANCE_TOL, carbon_balance_flag

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import test_conn_agri as ca                                  # noqa: E402 (barley case, RFTRA source)

CASE = os.path.join(HERE, 'data', 'crop_pcse', 'wheatw101_nl1993_pp.npz')

pytestmark = pytest.mark.skipif(not os.path.exists(CASE), reason='no PCSE reference file')

#: day (0 = sowing date) on which PCSE 6.0.13 raises CarbonBalanceError for the set of
#: `_late_error`: 1994-03-07, 133 days after 1993-10-25
PCSE_ERROR_DAY = 133


def _case():
    z = np.load(CASE)
    meta = json.loads(str(z['meta']))
    return z, meta, copy.deepcopy(meta['params'])


def _drv(z, i, n, dtype):
    f = lambda k: torch.full((n,), float(z['wx_' + k][i]), dtype=dtype)
    c = lambda v: torch.full((n,), float(v), dtype=dtype)
    return Drivers(tmin=f('TMIN'), tmax=f('TMAX'), irrad=f('IRRAD'), rain=f('RAIN'), e0=f('E0'),
                   es0=f('ES0'), et0=f('ET0'), lat=c(z['lat']), doy=c(z['doy'][i]))


def _engine(sets, index=None, n=None, dtype=torch.float64, days=280, **kw):
    cp = CropParams.from_sets(sets, index=index, n=n, dtype=dtype, start_type='sowing')
    return Wofost72(cp, mode='pp', max_days=days + 2, max_duration=[330] * cp.n, **kw)


def _run(z, sets, days, index=None, n=None, dtype=torch.float64, **kw):
    """Run `days` days; returns the engine (an error propagates with the day in `err_day`)."""
    w = _engine(sets, index, n, dtype, days, **kw)
    n = w.n
    w.start(_drv(z, 0, n, dtype))
    for i in range(1, days):
        try:
            w.advance(_drv(z, i, n, dtype))
        except Exception as e:
            e.err_day = i
            raise
    return w


def test_initial_biomass_not_conserved_raises():
    """FL at DVS 0 raised by 0.1: FL + FS + FO = 1.1, day-0 TAGP + TWRT = 52.5 against TDWI = 50."""
    z, meta, p = _case()
    p['FLTB'][1] += 0.1
    with pytest.raises(PartitioningError, match='initial biomass'):
        _run(z, [p], 5)


def test_initial_error_names_the_cell():
    z, meta, p = _case()
    bad = copy.deepcopy(p)
    bad['FSTB'][1] -= 0.05
    with pytest.raises(PartitioningError, match='cell 1'):
        _run(z, [p, bad], 5, index=[0, 1, 0])


def test_carbon_balance_error_on_the_day_pcse_raises():
    """FL at DVS 0.25 raised by 0.1: the sum is 1 at DVS 0 (initial biomass is fine) and above 1
    from DVS 0.1 on. PCSE raises CarbonBalanceError on day 133, so does the port."""
    z, meta, p = _case()
    p['FLTB'][5] += 0.1
    with pytest.raises(CarbonBalanceError, match='Carbon flows not balanced') as ei:
        _run(z, [p], 200)
    assert ei.value.err_day == PCSE_ERROR_DAY


def test_one_bad_cell_stops_the_batch():
    z, meta, p = _case()
    bad = copy.deepcopy(p)
    bad['FLTB'][5] += 0.1
    with pytest.raises(CarbonBalanceError, match='cell 1'):
        _run(z, [p, bad], 200, index=[0, 1, 0])


def test_consistent_set_runs():
    """The reference set passes both guards; its output is the PCSE output (test_crop_pcse)."""
    z, meta, p = _case()
    w = _run(z, [p], 200)
    assert float(w.s['tagp'][0]) > 0.0


def _rounding_set(tdwi=5000.0, extra=0.0):
    """A consistent set whose single-precision initial pools do not add up to TDWI exactly:
    FR = 0.262, FL = 0.255, FS = 0.745, FO = 0 at DVS 0 (FR + (FL + FS + FO)(1 - FR) = 1, and
    the same at every other node of the tables). `extra` is added to FL at DVS 0 (a real error)."""
    z, meta, p = _case()
    p['TDWI'] = tdwi
    p['FRTB'][1], p['FLTB'][1], p['FSTB'][1], p['FOTB'][1] = 0.262, 0.255 + extra, 0.745, 0.0
    return z, p


def test_float32_rounding_is_not_an_error():
    """In single precision the three products of the initial pools do not add up to TDWI to
    1e-4 kg/ha when TDWI is large: here |TDWI - TAGP - TWRT| = 4.9e-4 kg/ha at TDWI = 5000, PCSE's
    tolerance alone would refuse a consistent set. The tolerance of the initial check follows the
    precision (16 machine epsilons of TDWI), so the set runs."""
    z, p = _rounding_set()
    w = _engine([p], dtype=torch.float32, days=60, balance_check='flag')
    w.start(_drv(z, 0, 1, torch.float32))                    # does not raise
    raw = float((w.p.TDWI - w.s['tagp'] - w.s['twrt']).abs())
    assert raw > BALANCE_TOL                      # without the relaxation: PartitioningError
    assert raw <= 16 * torch.finfo(torch.float32).eps * 5000.0
    assert float(w.s['tagp'][0]) > 0.0
    w = _run(z, [p], 60, dtype=torch.float32)                 # and the whole run with the raising check
    assert float(w.s['tagp'][0]) > 0.0


def test_float32_relaxation_still_refuses_a_real_error():
    """The relaxed tolerance of single precision (9.5e-3 kg/ha at TDWI = 5000) is not a blanket
    pass: FL raised by 1e-5 (FR + (FL + FS + FO)(1 - FR) = 1.0000074) leaves 3.7e-2 kg/ha."""
    z, p = _rounding_set(extra=1e-5)
    with pytest.raises(PartitioningError, match='initial biomass'):
        _run(z, [p], 5, dtype=torch.float32)


# ------------------------------------------------------------ flag mode (no host read per day)
def _flag_days(z, p, days):
    """Run an engine in flag mode; returns (the first day whose flag is raised or None, its text)."""
    w = _engine([p], days=days, balance_check='flag')
    w.start(_drv(z, 0, 1, torch.float64))
    for i in range(days):
        if i:
            w.advance(_drv(z, i, 1, torch.float64))
        bad, message, values = carbon_balance_flag(w.s, w.r, w.t)
        if bool(bad):
            return w.t, message % tuple(float(v) for v in values)
    return None, None


def test_flag_mode_raises_nothing_and_names_the_same_day_and_text():
    """`balance_check='flag'` does not raise; the device flag is true on day 133 (the day PCSE and
    the raising engine stop on), with the text of the raised CarbonBalanceError."""
    z, meta, p = _case()
    p['FLTB'][5] += 0.1
    with pytest.raises(CarbonBalanceError) as ei:
        _run(z, [p], 200)
    day, text = _flag_days(z, p, 200)
    assert day == PCSE_ERROR_DAY
    assert text == str(ei.value)


def test_flag_mode_of_a_consistent_set_is_never_raised():
    z, meta, p = _case()
    assert _flag_days(z, p, 200) == (None, None)


def test_balance_check_must_be_raise_or_flag():
    z, meta, p = _case()
    with pytest.raises(ValueError, match='balance_check'):
        _engine([p], balance_check='ignore')


@contextlib.contextmanager
def _no_host_reads(device, monkeypatch):
    """CUDA: every synchronisation is an error. CPU: no conversion of a tensor to a Python number
    (item, bool, int, float, index, tolist) may happen; `reads` lists what was seen."""
    reads = []
    if device == 'cuda':
        torch.cuda.set_sync_debug_mode('error')
        try:
            yield reads
        finally:
            torch.cuda.set_sync_debug_mode('default')
        return
    with monkeypatch.context() as mp:
        for name in ('item', '__bool__', '__int__', '__float__', '__index__', 'tolist'):
            def spy(self, *a, _orig=getattr(torch.Tensor, name), _name=name, **k):
                reads.append(_name)
                return _orig(self, *a, **k)
            mp.setattr(torch.Tensor, name, spy)
        yield reads


def test_the_raising_engine_reads_every_day_and_the_spy_sees_it(monkeypatch):
    """The stand-alone engine reads one flag per day; checks that the host-read spy works."""
    z, meta, p = _case()
    w = _engine([p], balance_check='raise')
    w.start(_drv(z, 0, 1, torch.float64))
    with _no_host_reads('cpu', monkeypatch) as reads:
        for i in range(1, 11):
            w.advance(_drv(z, i, 1, torch.float64))
    assert len(reads) >= 10


def _runtime(device, params=None, days=60, n=3, **ledger):
    """The crop connector on the PCSE barley season (as in test_conn_agri), fed by a fixed RFTRA
    series, with `params` (default: the case's) as the crop's parameter set."""
    wx, lat, meta = ca._pcse()
    src = ca.RftraSource(n, days)
    crop = dict(connector='crop', params=params or meta['params'], lat=lat, n_cells=n,
                weather=wx, max_days=days)
    cfg = dict(run=dict(device=device, log=False, duration_days=days),
               modules=dict(src=dict(connector='two_store'), crop=crop),
               connections=[{'from': 'src.rftra', 'to': 'crop.rftra'}])
    if ledger:
        cfg['ledger'] = ledger
    return TorchVIC.from_dict(cfg, connectors=dict(src=src)), src, (wx, lat, meta)


def _bad_set(meta, table, node, add):
    p = copy.deepcopy(meta['params'])
    p[table][node] += add
    return p


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.gpu)])
def test_connector_compute_and_validate_read_nothing_on_the_host(device, monkeypatch):
    """After the first step (the start of the crop: the initial-biomass check reads once), the
    crop connector's compute and validate do no host read, on a GPU no synchronisation; the flags
    are read afterwards in one copy and none is raised for the reference set."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    m, src, _ = _runtime(device)
    with torch.inference_mode():
        m.initialize()
        m.step()
        c = m.runtime.connectors['crop']
        results = []
        with _no_host_reads(device, monkeypatch) as reads:
            for day in range(1, 40):
                ctx = Context(t=day * ca.DAY, t_end=(day + 1) * ca.DAY, step_index=day,
                              device=c.device, dtype=torch.float64)
                prop = c.compute({'rftra': src.series[day]}, ctx, ca.DAY)
                results.append(c.validate(prop, ctx))
                c.commit(prop, ctx)
        assert not reads, reads
        assert [resolve_problems(r) for r in results] == [[]] * len(results)


def _standalone_error(params, src, case, days):
    """The text of the CarbonBalanceError of the stand-alone engine for the connector's case."""
    wx, lat, meta = case
    n = src.n
    cp = CropParams.from_sets([params], n=n)
    latt = torch.full((n,), lat, dtype=torch.float64)
    with pytest.raises(CarbonBalanceError) as ei:
        simulate(cp, {k: v[:days] for k, v in wx.items()}, latt, mode='external',
                 rftra=src.series[:days])
    return str(ei.value)


def test_connector_rejects_the_step_on_a_partitioning_error():
    """FL at DVS 0 raised by 0.1: the crop's first step is rejected. The exception out of run() is
    StepRejected (not PartitioningError), the error is its __cause__ and in its text; nothing is
    committed."""
    wx, lat, meta = ca._pcse()
    m, src, _ = _runtime('cpu', _bad_set(meta, 'FLTB', 1, 0.1))
    with torch.inference_mode():
        m.initialize()
        with pytest.raises(StepRejected, match='PartitioningError: Error in partitioning of initial '
                                               'biomass') as ei:
            m.run()
    assert isinstance(ei.value.__cause__, PartitioningError)
    c = m.runtime.connectors['crop']
    assert c.day == 0 and not c.started


@pytest.mark.parametrize('device, speculate', [
    ('cpu', None),
    pytest.param('cuda', None, marks=pytest.mark.gpu),
    pytest.param('cuda', 8, marks=pytest.mark.gpu)])
def test_connector_rejects_the_day_the_carbon_balance_fails(device, speculate):
    """FL at DVS 0.25 raised by 0.1: the day's step is rejected by the crop's device flag (read
    with the runtime's other flags), with the text of the stand-alone engine's CarbonBalanceError.
    No exception of compute is involved (no __cause__); the crop stays on the day before. The same
    on a GPU when the steps run in a speculative window (rolled back, then checked one at a time)."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    wx, lat, meta = ca._pcse()
    p = _bad_set(meta, 'FLTB', 5, 0.1)
    kw = {} if speculate is None else dict(speculate=speculate)
    m, src, case = _runtime(device, p, **kw)
    text = _standalone_error(p, src, case, 60)
    day = int(text.split('on day ')[1].split(',')[0])
    with torch.inference_mode():
        m.initialize()
        with pytest.raises(StepRejected, match='Carbon flows not balanced on day %d' % day) as ei:
            m.run()
    assert len(ei.value.problems) == 1
    problem = ei.value.problems[0]
    if device == 'cpu':
        assert problem == 'crop: ' + text
    else:                                   # the GPU's last digits are not the CPU's
        assert problem.startswith('crop: ' + text.splitlines()[0])
    assert ei.value.__cause__ is None
    c = m.runtime.connectors['crop']
    assert c.started and c.day == day


def test_sowing_start_with_zero_emergence_sum_raises():
    """TSUMEM = 0 (transplanted rice sets) gives DVR = 0.1 * 0 / 0 = NaN at emergence, so the crop
    would never emerge and nothing would flag it. PCSE raises ZeroDivisionError; the port raises
    a ValueError at start. The same set starting at emergence is unaffected."""
    z, meta, p = _case()
    p['TSUMEM'] = 0.0
    with pytest.raises(ValueError, match='TSUMEM'):
        _run(z, [p], 5)
    p['CROP_START_TYPE'] = 'emergence'
    cp = CropParams.from_sets([p], dtype=torch.float64)
    w = Wofost72(cp, mode='pp', max_days=10, max_duration=[330])
    w.start(_drv(z, 0, 1, torch.float64))
    assert torch.isfinite(w.s['dvs']).all()


def test_finished_crops_run_past_leaf_store():
    """A finished crop does not need leaf-cohort storage: the run may be longer than max_days."""
    z, meta, sets = _case()
    dt = torch.float64
    cp = CropParams.from_sets([sets], n=2, dtype=dt, start_type='sowing')
    w = Wofost72(cp, mode='pp', max_days=100, max_duration=[60] * cp.n)
    w.start(_drv(z, 0, 2, dt))
    for i in range(1, 110):
        w.advance(_drv(z, i, 2, dt))
    assert bool(w.done.all())


def test_growing_crop_with_short_leaf_store_raises_clear_error():
    z, meta, sets = _case()
    dt = torch.float64
    cp = CropParams.from_sets([sets], n=1, dtype=dt, start_type='sowing')
    w = Wofost72(cp, mode='pp', max_days=50, max_duration=[330])
    w.start(_drv(z, 0, 1, dt))
    with pytest.raises(ValueError, match='max_days=50 is too short'):
        for i in range(1, 80):
            w.advance(_drv(z, i, 1, dt))
