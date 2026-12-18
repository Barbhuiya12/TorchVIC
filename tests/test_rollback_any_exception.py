"""What a step that ends in an exception leaves behind.

The day-coupled connectors commit each day inside VIC's compute, so a step
that does not commit has to bring them back to the window's start, whatever
the exception. A step that has committed (the clock has moved) is over: an
exception after it (a checkpoint that cannot be written, the deferred
ledger check) leaves the connectors, the buffers, the ledger rows and the
clock as the step left them, the day-coupled connectors included.

The first half uses a stand-in coupler on two-store connectors; the second
half the real day-coupled case (VIC's Stehekin sample, `window_days: 4`
with a daily irrigation model, as in test_coupling_daily.py)."""
import errno
import os
import sys

import pytest

torch = pytest.importorskip('torch')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from torchvic import case as _case                       # noqa: E402
from torchvic.coupling import (CouplingError, StepRejected,  # noqa: E402
                               TorchVIC)
from torchvic.coupling.runtime import Runtime            # noqa: E402

DAY = 86400.0


# ---------------------------------------------------------------------------
# a stand-in coupler on two-store connectors
# ---------------------------------------------------------------------------
class _Coupler(object):
    """What a step reads of a coupler, with nothing in it."""

    def __init__(self):
        self.rolled = 0
        self.flags, self.pend, self.transfers = [], [], []

    def commit_outputs(self):
        pass

    def rollback(self):
        self.rolled += 1


def _model(**extra):
    return TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=4),
        modules=dict(up=dict(connector='two_store', n=2, grid='g'),
                     down=dict(connector='two_store', n=2, grid='g')),
        connections=[{'from': 'up.outflow', 'to': 'down.inflow'}],
        **extra)).initialize()


def _register(monkeypatch, cp):
    """`cp` registered on the runtime by the compute of every step, as a
    day-coupled connector's coupler is."""
    real = Runtime._compute

    def compute(self, *a, **k):
        if cp not in self._couplers:
            self._couplers.append(cp)
        return real(self, *a, **k)
    monkeypatch.setattr(Runtime, '_compute', compute)


def _commit_fails(m, name='down'):
    def bad_commit(proposal, context):
        raise RuntimeError('commit failed')
    m.connector(name).commit = bad_commit


@pytest.mark.parametrize('exc', [KeyError('boom'), RuntimeError('boom'),
                                 StepRejected(0, ['boom'])])
def test_couplers_are_rolled_back_on_any_exception(monkeypatch, exc):
    m = _model()
    cp = _Coupler()

    def bad_step(self, t, due):
        self._couplers.append(cp)
        raise exc
    monkeypatch.setattr(Runtime, '_step', bad_step)
    with pytest.raises(type(exc)):
        m.runtime.step()
    assert cp.rolled == 1
    assert m.runtime._couplers == []


def test_an_exception_in_the_commit_loop_rolls_the_couplers_back(monkeypatch):
    m = _model()
    cp = _Coupler()
    _register(monkeypatch, cp)
    _commit_fails(m)
    with pytest.raises(RuntimeError, match='commit failed'):
        m.runtime.step()
    assert cp.rolled == 1
    assert (m.runtime.time.t, m.runtime.tick) == (0.0, 0)
    assert m.runtime._couplers == []


@pytest.mark.xfail(strict=True, reason='a connector whose commit already ran '
                   'is not restored when a later connector\'s commit raises '
                   '(only the day-coupled connectors are)')
def test_the_commit_loop_restores_the_connectors_that_committed():
    m = _model()
    up = m.connector('up')
    a, b, t = up.a.clone(), up.b.clone(), up.t
    _commit_fails(m)
    with pytest.raises(RuntimeError, match='commit failed'):
        m.runtime.step()
    assert torch.equal(up.a, a) and torch.equal(up.b, b) and up.t == t


def _enospc(self, path=None):
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


def _flush_failed(self):
    raise CouplingError('deferred ledger check (already committed, '
                        'not rolled back):\n  - boom')


@pytest.mark.parametrize('where', ['checkpoint', 'ledger_flush'])
def test_a_committed_step_keeps_its_couplers(monkeypatch, tmp_path, where):
    """An exception after the clock has moved does not roll the couplers
    back: they stay with the connectors, the buffers, the ledger rows and
    the clock."""
    if where == 'checkpoint':
        m = _model(checkpoint=dict(every=1, path=str(tmp_path / 'ck.pt')))
        monkeypatch.setattr(Runtime, 'save_checkpoint', _enospc)
        exc, steps = OSError, 1
    else:
        m = _model(ledger=dict(check_every=2))
        monkeypatch.setattr(Runtime, 'flush_ledger', _flush_failed)
        exc, steps = CouplingError, 2
    cp = _Coupler()
    _register(monkeypatch, cp)
    for _ in range(steps - 1):
        m.runtime.step()
    with pytest.raises(exc):
        m.runtime.step()
    assert cp.rolled == 0
    assert (m.runtime.time.t, m.runtime.tick) == (steps * DAY, steps)
    assert m.runtime._couplers == []
    assert m.connector('up').t == steps * DAY


# ---------------------------------------------------------------------------
# the real day-coupled case
# ---------------------------------------------------------------------------
STEHE = _paths.relocated_global(_paths.STEHE_IMAGE_GLOBAL,
                                set_options={'SNOW_BAND': 'FALSE'})
@pytest.fixture
def _stehe_env(monkeypatch):
    monkeypatch.setenv('test_data_dir', _paths.SAMPLES)
    if not os.path.exists(STEHE) or not os.path.isdir(
            os.path.join(_paths.SAMPLES, 'image', 'Stehekin')):
        pytest.skip('VIC\'s Stehekin sample is not present')


def _agg3(tmp_path):
    """STEHE with a history stream that closes a record every 3 days."""
    out = tmp_path / 'global_agg3.txt'
    out.write_text('\n'.join(
        'AGGFREQ NDAYS 3' if ln.split()[:1] == ['AGGFREQ'] else ln
        for ln in open(STEHE, encoding='utf-8').read().splitlines()) + '\n')
    return str(out)


def _daily(vic=None, glob=None, **extra):
    """VIC in 4-day windows with the daily irrigation stand-in day-coupled
    to it; returns (model, irrigator)."""
    from test_coupling_daily import Irrigator
    glob = glob or STEHE
    c = _case.load(glob, device='cpu', log=lambda *a: None)
    area = torch.as_tensor(c.dom.area * c.dom.frac, dtype=torch.float64)
    irr = Irrigator(area)
    m = TorchVIC.from_dict(
        dict(run=dict(device='cpu', log=False),
             modules=dict(vic=dict(dict(global_param=glob, window_days=4,
                                        day_coupled=['irr']), **(vic or {})),
                          irr=dict(connector='two_store')),
             connections=[{'from': 'vic.soil_moisture',
                           'to': 'irr.soil_moisture', 'lag': 1},
                          {'from': 'irr.water', 'to': 'vic.soil_add'}],
             **extra),
        connectors=dict(irr=irr))
    return m, irr


def _where(m, irr):
    """(irrigation days, VIC days, clock in days): equal when the run is
    consistent."""
    return (irr.days, m.connector('vic').t_step // 24,
            m.runtime.time.t / DAY)


@pytest.mark.reference
def test_a_failure_before_the_commit_leaves_irrigation_with_vic(
        monkeypatch, _stehe_env):
    """An exception that is not StepRejected, after the window's compute:
    the irrigation days of the window are undone, and the retry runs the
    window once."""
    m, irr = _daily()

    def bad_flags(dflags, F, problems):
        raise RuntimeError('device flag read failed')
    with torch.inference_mode():
        m.initialize()
        with monkeypatch.context() as mp:
            mp.setattr(Runtime, '_raise_flags', staticmethod(bad_flags))
            with pytest.raises(RuntimeError, match='flag read failed'):
                m.step()
        assert _where(m, irr) == (0, 0, 0)
        m.step()
        assert _where(m, irr) == (4, 4, 4)


@pytest.mark.reference
@pytest.mark.parametrize('where', ['checkpoint', 'ledger_flush'])
def test_a_failure_after_the_commit_leaves_irrigation_with_vic(
        monkeypatch, tmp_path, _stehe_env, where):
    """A checkpoint that cannot be written (disk full) or the deferred
    ledger check that fails, after the window committed: irrigation, VIC and
    the clock are all at the window's end, and a caller that goes on does
    not run the window's days twice."""
    if where == 'checkpoint':
        m, irr = _daily(checkpoint=dict(every=1,
                                        path=str(tmp_path / 'ck.pt')))
        fail, exc, steps, nxt = ('save_checkpoint', _enospc), OSError, 1, 8
    else:
        m, irr = _daily(ledger=dict(check_every=2))
        fail, exc, steps, nxt = ('flush_ledger', _flush_failed), \
            CouplingError, 2, 10
    with torch.inference_mode():
        m.initialize()
        for _ in range(steps - 1):
            m.step()
        with monkeypatch.context() as mp:
            mp.setattr(Runtime, *fail)
            with pytest.raises(exc):
                m.step()
        d = 4 * steps
        assert _where(m, irr) == (d, d, d)
        m.step()
        assert _where(m, irr) == (nxt, nxt, nxt)


@pytest.mark.reference
def test_a_commit_that_raises_leaves_irrigation_with_vic(tmp_path, _stehe_env):
    """A window that does not end on an AGGFREQ boundary of a streamed
    history is refused by VIC's commit, after the window was computed: the
    irrigation days of the window are undone with it."""
    m, irr = _daily(vic=dict(stream=True, core='5.1.0'),
                    glob=_agg3(tmp_path), output=dict(dir=str(tmp_path)))
    with torch.inference_mode():
        m.initialize()
        with pytest.raises(CouplingError, match='AGGFREQ'):
            m.step()
    assert _where(m, irr) == (0, 0, 0)
    assert m.connector('vic').state is None
