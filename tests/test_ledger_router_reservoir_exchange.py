"""The water a reservoir takes from the router and the release and spill it
gives back is an exchange between two modules, declared by both (`X_out_Q`,
`X_in_Q`), so the coupled row's boundary terms are what crossed the boundary:
the outlets' discharge leaves, nothing enters."""
import pytest

torch = pytest.importorskip('torch')

from test_coupling_routing import (DEVICES, combined_run, network,   # noqa: E402
                                   reservoir_run)

DAY = 86400.0


def _check(m):
    L = m.ledger
    assert L.balances and all(r['ok'] for r in L.balances)
    assert L.coupled and all(r['ok'] for r in L.coupled)
    rc = m.connector('routing')
    q = m.outputs('routing')['discharge']
    out = float(q[:, rc.outlet_idx.cpu()].sum()) * DAY
    qb = sum(r['Q_boundary'] for r in L.coupled)
    ib = sum(r['I_boundary'] for r in L.coupled)
    # the water the dams supply to users leaves the domain too (no
    # connection takes it)
    supplied = float(m.connector('reservoir').engine.cum['withdrawn'].sum())
    assert qb == pytest.approx(out + supplied, rel=1e-9)
    assert abs(ib) < 1e-9 * out
    # the two modules declare the same exchange
    res = [r for r in L.balances if r['module'] == 'reservoir']
    rou = [r for r in L.balances if r['module'] == 'routing']
    assert sum(r['X_in_Q'] for r in res) == pytest.approx(
        sum(r['X_out_Q'] for r in rou), rel=1e-9)
    assert sum(r['X_out_Q'] for r in res) == pytest.approx(
        sum(r['X_in_Q'] for r in rou), rel=1e-9)
    assert sum(r['X_in_Q'] for r in res) > 0


@pytest.mark.parametrize('device', DEVICES)
def test_reservoir_exchange_is_internal(device):
    net, gauges, area, table = network()
    m, dams, rk, cells = reservoir_run(device, net, gauges, area, table,
                                       user=False)
    m.initialize().run()
    _check(m)


@pytest.mark.parametrize('device', DEVICES)
def test_combined_sweep_exchange_is_internal(device):
    net, gauges, area, table = network(nt=40)
    m, dams, rk, cells = combined_run(device, net, gauges, area, table * 3.0)
    m.initialize().run()
    _check(m)
