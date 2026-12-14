"""Heat of injected water relaxes toward the equilibrium temperature.

Runoff enters the stream with temperature T0 and relaxes to the equilibrium
temperature Te of the cell it left at rate kT:  T(t) = Te + (T0 - Te) exp(-kT t).
Injected water (return flow, reservoir release, withdrawal return) must follow
the same law with T0 = the injected temperature and Te = Te of the injection
site's cell.  The heat is carried by two linear routers (kernels exp(-kT l dt)
and 1 - exp(-kT l dt)); an injection has to feed both.
"""
import numpy as np
import pytest
import torch

from torchvic.model import routing
from torchvic.quality import WaterQuality, heat
from test_quality import DEVS, DT, MET, STEP, make


def reach_inj(dev, lag=3, L=8):
    """One cell and node; runoff arrives with no delay, an injection at the
    node's site is delivered `lag` steps later (delta kernel)."""
    uh = torch.zeros(L, 1, dtype=DT, device=dev)
    uh[0, 0] = 1.0
    kern = torch.zeros(1, L, dtype=DT, device=dev)
    kern[0, lag] = 1.0
    r = routing.StepRouter(np.array([0]), np.array([0]), uh, np.array([1.0]), 1,
                           STEP, site_node=[0], inj=([0], np.array([0]), kern),
                           site_level=[0])
    return r, np.array([1000.0 * STEP])


def _te(met):
    return heat.equilibrium_temperature(met['t_air'], met['vp'], met['wind'],
                                        met['sw'], 0.06, 0.0)[0].item()


def _inject_once(dev, lag, tinj, k_ref=30.0, h=1.0, v=1000.0, nt=8):
    """tinj None: water injected without a temperature (carries no heat, 0 C)."""
    r, area = reach_inj(dev, lag=lag)
    wq = WaterQuality(r, area, temperature=dict(depth=h, k_ref=k_ref),
                      site_cells=[0])
    met = MET(dev, 10.0, 0.0)
    te = _te(met)
    z = torch.zeros(1, dtype=DT, device=dev)
    outs = []
    for t in range(nt):
        outs.append(wq.step(z, met=met, t_runoff=torch.full((1,), te, dtype=DT, device=dev),
                            inject=torch.tensor([v if t == 0 else 0.0], dtype=DT, device=dev),
                            inject_temp=None if tinj is None else
                            torch.tensor([tinj], dtype=DT, device=dev)))
    kT = float(heat.relaxation_rate(k_ref, torch.tensor(h, dtype=DT)))
    return wq, outs, te, kT


@pytest.mark.parametrize('dev', DEVS)
@pytest.mark.parametrize('tinj', [25.0, 2.0])
def test_injected_heat_relaxes_to_equilibrium(dev, tinj):
    lag = 3
    wq, outs, te, kT = _inject_once(dev, lag, tinj)
    # the injection kernel of the reach delivers at `lag` steps
    got = outs[lag]['t'][0].item()
    want = te + (tinj - te) * np.exp(-kT * lag * STEP)
    assert abs(got - want) < 1e-10, (got, want)


@pytest.mark.parametrize('dev', DEVS)
def test_injection_without_temperature_takes_the_air_temperature(dev):
    """Without inject_temp the water enters at the air temperature of the
    site's cell (floored at 0 C), as runoff does without t_runoff, and then
    relaxes to Te."""
    lag = 3
    wq, outs, te, kT = _inject_once(dev, lag, None)
    tair = 10.0                                  # MET(dev, 10.0, 0.0)
    want = te + (tair - te) * np.exp(-kT * lag * STEP)
    assert abs(outs[lag]['t'][0].item() - want) < 1e-10
    # a cold cell: floored at 0 C
    r, area = reach_inj(dev, lag=lag)
    wq = WaterQuality(r, area, temperature=dict(depth=1.0), site_cells=[0])
    met = MET(dev, -5.0, 0.0)
    ted = _te(met)
    z = torch.zeros(1, dtype=DT, device=dev)
    outs = [wq.step(z, met=met, t_runoff=torch.zeros(1, dtype=DT, device=dev),
                    inject=torch.tensor([1000.0 if t == 0 else 0.0],
                                        dtype=DT, device=dev))
            for t in range(6)]
    kT = float(heat.relaxation_rate(30.0, torch.tensor(1.0, dtype=DT)))
    want = ted + (0.0 - ted) * np.exp(-kT * lag * STEP)
    assert abs(outs[lag]['t'][0].item() - want) < 1e-10


@pytest.mark.parametrize('dev', DEVS)
def test_injection_at_equilibrium_temperature_stays_there(dev):
    wq, outs, te, kT = _inject_once(dev, 3, _te(MET(dev, 10.0, 0.0)))
    assert abs(outs[3]['t'][0].item() - _te(MET(dev, 10.0, 0.0))) < 1e-10


@pytest.mark.parametrize('dev', DEVS)
def test_injected_heat_ledger_closes(dev):
    wq, outs, te, kT = _inject_once(dev, 3, 25.0)
    hl = wq.ledger()['heat']
    assert hl.abs().max() < 1e-10 * 1000.0 * 25.0


@pytest.mark.parametrize('dev', DEVS)
@pytest.mark.parametrize('site', [0, 1])
def test_network_injection_at_site_equilibrium_stays_there(dev, site):
    """Cells with different forcing: water injected at a site at that cell's
    equilibrium temperature keeps it all the way down the network, since the
    relaxation target of the injection is Te of the site's own cell."""
    cells = [7, 60]
    net, area, r, gen = make(dev, sites=cells)
    n = net.n
    met = {k: v.expand(n).contiguous().clone() for k, v in MET(dev, 10.0, 0.0).items()}
    met['t_air'][60] = 18.0
    met['vp'][60] = 0.6108 * np.exp(17.27 * 18.0 / (18.0 + 237.3))
    te_all = heat.equilibrium_temperature(met['t_air'], met['vp'], met['wind'],
                                          met['sw'])[0]
    assert abs(te_all[7].item() - te_all[60].item()) > 1.0
    wq = WaterQuality(r, area, temperature=dict(depth=1.0), site_cells=cells)
    z = torch.zeros(n, dtype=DT, device=dev)
    tin = te_all[torch.tensor(cells, device=dev)].clone()
    vol = torch.zeros(2, dtype=DT, device=dev)
    vol[site] = 2e5
    seen = 0
    for t in range(40):
        o = wq.step(z, met=met, t_runoff=te_all,
                    inject=vol * (t == 0), inject_temp=tin)
        ok = o['q'] > 1e-3
        if ok.any():
            seen += int(ok.sum())
            assert (o['t'][ok] - te_all[cells[site]]).abs().max() < 1e-9
    assert seen > 0
    hl = wq.ledger()['heat']
    assert hl.abs().max() < 1e-9 * 2e5 * te_all.max().item()


@pytest.mark.parametrize('dev', DEVS)
def test_network_warm_injection_never_colder_than_equilibrium(dev):
    """Water injected warmer than Te cools towards Te from above: every node
    stays within [Te, T_inj], and the heat ledger closes.  (Without the
    complement term the heat decays to 0 C and the temperature falls below Te.)"""
    cells = [7, 60]
    net, area, r, gen = make(dev, sites=cells)
    n = net.n
    met = {k: v.expand(n).contiguous() for k, v in MET(dev, 10.0, 0.0).items()}
    te = _te(MET(dev, 10.0, 0.0))
    wq = WaterQuality(r, area, temperature=dict(depth=1.0), site_cells=cells)
    z = torch.zeros(n, dtype=DT, device=dev)
    tin = torch.full((2,), 25.0, dtype=DT, device=dev)
    seen = 0
    for t in range(60):
        o = wq.step(z, met=met, t_runoff=torch.full((n,), te, dtype=DT, device=dev),
                    inject=torch.tensor([2e5, 3e5], dtype=DT, device=dev) * (t < 3),
                    inject_temp=tin)
        ok = o['q'] > 1e-3
        if ok.any():
            seen += int(ok.sum())
            assert (o['t'][ok] >= te - 1e-9).all() and (o['t'][ok] <= 25.0 + 1e-9).all()
    assert seen > 0
    assert wq.ledger()['heat'].abs().max() < 1e-9 * 3e5 * 25.0 * 3


def _injection_run(dev, depth, constituents=None, with_temp=True):
    cells = [7, 60]
    net, area, r, gen = make(dev, sites=cells)
    n = net.n
    met = {k: v.expand(n).contiguous().clone()
           for k, v in MET(dev, 10.0, 50.0).items()}
    met['t_air'][60] = 18.0
    wq = WaterQuality(r, area, constituents, temperature=dict(depth=depth),
                      site_cells=cells)
    z = torch.zeros(n, dtype=DT, device=dev)
    tin = torch.tensor([25.0, 3.0], dtype=DT, device=dev) if with_temp else None
    outs = []
    for t in range(30):
        outs.append(wq.step(
            z, met=met, t_runoff=torch.full((n,), 4.0, dtype=DT, device=dev),
            inject=torch.tensor([2e5, 3e5], dtype=DT, device=dev) * (t < 3),
            inject_temp=tin))
    return wq, torch.stack([o['t'] for o in outs])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('with_temp', [True, False])
@pytest.mark.parametrize('per_cell_depth', [False, True])
def test_cuda_fast_paths_equal_the_cpu_router(per_cell_depth, with_temp):
    """The fused sweep (`_sweep_fast`) and the stacked channels
    (`UniformChannels.put`, scalar depth) or the per-cell channels (a depth
    per cell) feed the complement router as the CPU sweep does."""
    n = make('cpu')[0].n
    depth = (torch.full((n,), 1.0, dtype=DT) if per_cell_depth else 1.0)
    cpu, tc = _injection_run('cpu', depth, with_temp=with_temp)
    gdepth = depth.cuda() if per_cell_depth else depth
    gpu, tg = _injection_run('cuda', gdepth, with_temp=with_temp)
    assert gpu.uniform is (not per_cell_depth)
    assert isinstance(gpu.r, type(make('cuda')[2]))
    assert torch.allclose(tg.cpu(), tc, rtol=0, atol=1e-9)
    hc = cpu.ledger()['heat'].abs().max().item()
    hg = gpu.ledger()['heat'].cpu().abs().max().item()
    assert hg < 1e-9 * 3e5 * 25.0 and hc < 1e-9 * 3e5 * 25.0
    # heat of the complement router: V Te put at the two sites
    assert abs(gpu.temp[1].injected.sum().item()
               - cpu.temp[1].injected.sum().item()) < 1e-6 * abs(
                   cpu.temp[1].injected.sum().item())
