"""`lag: N` on a state connection delivers the export accepted N intervals
earlier (None until there is one), as a flux connection shifts its window by
N intervals; a restart carries that history."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import (Balance, Connector, Proposal, TorchVIC,   # noqa: E402
                               VarSpec, registry)
from torchvic.coupling.toy import TwoStoreConnector                       # noqa: E402


class Rec(Connector):
    name = 'rec'
    backends = ('cpu',)
    interval_s = 86400.0
    inputs = (VarSpec('x', 'mm', ('cell',), kind='state', grid='g'),)

    def __init__(self, **k):
        super().__init__(**k)
        self.seen = []

    def compute(self, inputs, context, dt):
        v = inputs.get('x')
        self.seen.append(None if v is None else float(v[0]))
        return Proposal(self.name, context.t, context.t + dt, state=None,
                        balance=Balance())

    def commit(self, p, c):
        pass


registry.register('rec_state_lag', lambda **k: Rec(**k), 'test', replace=True)


def _model(lag, days=8):
    return TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=days),
        modules=dict(up=dict(connector='two_store', n=1, grid='g'),
                     rec=dict(connector='rec_state_lag')),
        connections=[{'from': 'up.store_b', 'to': 'rec.x', 'lag': lag}]))


@pytest.mark.parametrize('lag', [1, 2, 3, 5])
def test_state_lag_n_delays_by_n_intervals(lag):
    m0 = _model(0).initialize()
    m0.run()
    now = m0.connector('rec').seen          # this interval's export
    m = _model(lag).initialize()
    m.run()
    got = m.connector('rec').seen
    assert got == [None] * lag + now[:len(now) - lag]


def test_state_lag_history_survives_a_restart(tmp_path):
    lag = 3
    a = _model(lag).initialize()
    a.run()
    b = _model(lag).initialize()
    b.run(until=4 * 86400)
    ck = b.save_checkpoint(str(tmp_path / 'ck.pt'))
    r = _model(lag).initialize()
    r.load_checkpoint(ck)
    r.run()
    assert r.connector('rec').seen == a.connector('rec').seen[4:]


# -- producer and consumer with different intervals ---------------------------
class Logged(TwoStoreConnector):
    """two_store that logs (start time, store_b of element 0) of every
    committed interval."""

    def __init__(self, **k):
        super().__init__(**k)
        self.log = []

    def commit(self, proposal, context):
        super().commit(proposal, context)
        self.log.append((proposal.t0, float(proposal.exports['store_b'][0])))


class RecIv(Rec):
    def __init__(self, interval_s=86400.0, **k):
        super().__init__(**k)
        self.interval_s = float(interval_s)
        self.times = []

    def compute(self, inputs, context, dt):
        self.times.append(context.t)
        return super().compute(inputs, context, dt)


registry.register('rec_state_lag_iv', lambda **k: RecIv(**k), 'test',
                  replace=True)


def _run_iv(lag, dp_days, dc_days, days=12):
    up = Logged(n=1, grid='g', interval_s=dp_days * 86400.0)
    m = TorchVIC.from_dict(
        dict(run=dict(device='cpu', log=False, duration_days=days),
             modules=dict(up=dict(connector='two_store'),
                          rec=dict(connector='rec_state_lag_iv',
                                   interval_s=dc_days * 86400.0)),
             connections=[{'from': 'up.store_b', 'to': 'rec.x', 'lag': lag}]),
        connectors=dict(up=up)).initialize()
    m.run()
    return up.log, m.connector('rec')


@pytest.mark.parametrize('dp,dc', [(1, 2), (2, 1), (1, 3), (2, 3)])
@pytest.mark.parametrize('lag', [1, 2, 3])
def test_state_lag_counts_consumer_intervals(lag, dp, dc):
    log, rec = _run_iv(lag, dp, dc)
    assert len(rec.seen) == len(rec.times) > 1
    for t, got in zip(rec.times, rec.seen):
        # lag 1 reads the last accepted export; lag N the one that was the
        # last accepted when the consumer read N - 1 of its intervals earlier
        # (the producer intervals that began before that time)
        tau = t - (lag - 1) * dc * 86400.0
        have = [v for (t0, v) in log if t0 < tau]
        want = have[-1] if have else None
        assert got == want, (lag, dp, dc, t, got, want)
