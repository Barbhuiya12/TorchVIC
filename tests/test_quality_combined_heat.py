"""The combined reservoir + quality sweep (`ReservoirQuality._sweep`): the
water a dam releases enters the river with the store's heat and relaxes to the
equilibrium temperature Te of the dam's cell, like any injected water, so the
complement router receives V Te for every active dam's release; a dam not yet
built passes the water only and adds no heat."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.quality import heat                                   # noqa: E402
from test_coupling_routing import (DEVICES, combined_run, network)  # noqa: E402


def _te():
    f = lambda v: torch.tensor([v], dtype=torch.float64)
    return float(heat.equilibrium_temperature(
        f(12.0), f(0.9), f(2.0), f(180.0))[0])       # QUAL's met constants


@pytest.mark.parametrize('device', DEVICES)
def test_dam_release_feeds_the_complement_router(device):
    net, gauges, area, table = network(nt=40)
    m, dams, rk, cells = combined_run(device, net, gauges, area, table * 3.0)
    m.initialize().run()
    w = m.connector('quality').wq
    r = m.connector('routing').router
    water = float(r.injected.sum())
    assert water > 0
    got = float(w.temp[1].injected.sum())
    assert got == pytest.approx(_te() * water, rel=1e-9)
    # the heat ledger still closes node by node
    led = m.connector('quality').mass_ledger()
    scale = float((w.temp[0].in_runoff + w.temp[1].in_runoff).abs().max())
    assert float(led['heat'].abs().max()) < 1e-9 * scale


@pytest.mark.parametrize('device', DEVICES)
def test_a_dam_not_yet_built_adds_no_heat(device):
    net, gauges, area, table = network(nt=20)
    m, dams, rk, cells = combined_run(device, net, gauges, area, table,
                                      build_year=3000, request=0.0)
    m.initialize().run()
    w = m.connector('quality').wq
    assert float(m.connector('routing').router.injected.sum()) > 0   # water passes
    assert float(w.temp[1].injected.sum()) == 0.0
