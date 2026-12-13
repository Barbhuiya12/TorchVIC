"""A speculative window that fails is redone from the state at its start,
also for a connector that updates its state in place on the CPU (the router's
ring): the snapshot must not alias the live tensors."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import Balance, StepRejected, TorchVIC      # noqa: E402
from test_coupling_routing import DAY, Source, network             # noqa: E402


class LeakySource(Source):
    """Closes its own balance except on `leak_day`, where it books 1e6 m3
    too much."""

    def __init__(self, table, area, leak_day):
        super().__init__(table, area)
        self.leak_day = leak_day

    def compute(self, inputs, context, dt):
        p = super().compute(inputs, context, dt)
        if int(round(context.t / DAY)) == self.leak_day:
            p.balance = Balance(P=p.balance.P,
                                Q_out=p.balance.Q_out + 1.0e6,
                                n_terms=p.balance.n_terms,
                                scale=p.balance.scale)
        return p


def _run(spec, leak_day=6):
    net, gauges, area, table = network()
    src = LeakySource(table, area, leak_day)
    rk = dict(net=net, gauge_cells=gauges, area=area, cell_uh=[0.3, 0.5, 0.2])
    m = TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False),
        modules=dict(src=dict(connector='two_store'),
                     routing=dict(connector='routing', **rk)),
        connections=[{'from': 'src.total_runoff', 'to': 'routing.inflow'}],
        ledger=dict(speculate=spec)), connectors=dict(src=src))
    m.initialize()
    with pytest.raises(StepRejected) as e:
        m.run()
    return m, e.value.t


def test_the_replayed_window_ends_in_the_checked_runs_state():
    a, ta = _run(0)
    b, tb = _run(4)
    assert ta == tb
    assert b.runtime.spec_replays >= 1
    ra, rb = a.connector('routing').router, b.connector('routing').router
    assert torch.equal(ra.ring, rb.ring)
    assert torch.equal(ra.out, rb.out)
    assert a.runtime.tick == b.runtime.tick
    assert torch.equal(a.outputs('routing')['discharge'],
                       b.outputs('routing')['discharge'])
