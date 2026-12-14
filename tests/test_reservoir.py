"""Reservoir engine: storage transitions, limits, conservation with the
stepping router, restart equality, timing."""
import time
import numpy as np
import pytest
import torch

from torchvic.model import river_network as rn
from torchvic.reservoir import (Reservoirs, ReservoirParams, RULE_HANASAKI,
                                RULE_TARGET, RULE_PASS)

DT = 86400.0
F64 = torch.float64


@pytest.fixture(autouse=True)
def _on_cpu():
    was = torch.empty(0).device
    torch.set_default_device('cpu')
    yield
    torch.set_default_device(was)


def tree_net(n, length=50000.0):
    """Heap-shaped binary tree draining to cell 0."""
    down = np.array([-1] + [(i - 1) // 2 for i in range(1, n)])
    ln = np.where(down >= 0, length, 0.0)
    return rn.RiverNetwork(down, ln)


def make(sites, n=15, device='cpu', **kw):
    net = tree_net(n)
    area = np.full(n, 4e7)
    r, info = rn.build_step_router(net, [0], area, DT, site_cells=np.array(sites),
                                   device=device)
    return net, r


def mk(sites, cap, device='cpu', n=15, **kw):
    net, r = make(sites, n, device)
    p = ReservoirParams(site=np.arange(len(sites)), capacity=np.asarray(cap, float), **kw)
    return r, Reservoirs(p, r)


# -- arithmetic of one operation (no routing) ---------------------------------
def op(res, I, request=0.0, evap=0.0):
    R = res.R
    ix = torch.arange(R)
    f = lambda v: torch.as_tensor(np.broadcast_to(np.asarray(v, float), (R,)).copy())
    return res.operate_all(f(I), f(request), f(evap))


def test_fill_then_spill_is_conservative():
    r, res = mk([1], [100.0], rule=RULE_TARGET, target_frac=np.ones(12),
                relax_steps=1e300, init_frac=0.0)
    S0, tot_in, tot_out = 0.0, 0.0, 0.0
    for _ in range(12):
        d = op(res, 30.0)
        tot_in += 30.0
        tot_out += float(d)
        S = float(res.storage)
        assert S <= 100.0 + 1e-12
    assert S == 100.0                       # full
    assert tot_in - tot_out == pytest.approx(S, abs=1e-9)    # nothing vanished
    d = op(res, 30.0)                       # full: all spills
    assert float(d) == pytest.approx(30.0, rel=1e-12) and float(res.last['spill']) == pytest.approx(30.0, rel=1e-12)


def test_empty_to_dead_storage_and_not_below():
    r, res = mk([1], [100.0], dead=[20.0], rule=RULE_TARGET,
                target_frac=np.zeros(12), relax_steps=1.0, init_frac=0.6)
    d = op(res, 0.0)
    assert float(res.storage) == pytest.approx(20.0)
    assert float(d) == pytest.approx(40.0)
    d = op(res, 0.0)
    assert float(res.storage) == 20.0 and float(d) == 0.0
    d = op(res, 5.0)                        # inflow passes through the outlet
    assert float(res.storage) == pytest.approx(20.0) and float(d) == pytest.approx(5.0)


def test_environmental_flow_and_its_limit():
    Q = 2.0 / DT                              # 2 m3 per step
    r, res = mk([1], [100.0], dead=[10.0], q_env=[Q], rule=RULE_TARGET,
                target_frac=np.ones(12), relax_steps=1e300, init_frac=0.5)
    d = op(res, 0.0)
    assert float(res.last['env']) == pytest.approx(2.0) and float(d) == pytest.approx(2.0)
    res.storage.fill_(10.5)                   # only 0.5 above dead storage
    d = op(res, 0.0)
    assert float(res.last['env']) == pytest.approx(0.5)
    assert float(res.storage) == pytest.approx(10.0)


def test_withdrawal_limited_by_storage_above_dead():
    r, res = mk([1], [100.0], dead=[20.0], rule=RULE_TARGET,
                target_frac=np.ones(12), relax_steps=1e300, init_frac=0.5)
    op(res, 0.0, request=10.0)
    assert float(res.last['withdrawn']) == 10.0 and float(res.storage) == 40.0
    op(res, 5.0, request=1000.0)
    assert float(res.last['withdrawn']) == pytest.approx(25.0)   # 40 + 5 - 20
    assert float(res.storage) == pytest.approx(20.0)
    assert float(res.last['release']) == 0.0


def test_evaporation_from_area_storage_relation():
    r, res = mk([1], [100.0], area_max=[10.0], area_exp=[1.0], rule=RULE_TARGET,
                target_frac=np.ones(12), relax_steps=1e300, init_frac=0.5)
    op(res, 0.0, evap=0.2)                    # A = 10 * 0.5 = 5 m2, 0.2 m
    assert float(res.last['evap']) == pytest.approx(1.0)
    assert float(res.storage) == pytest.approx(49.0)


def test_rule_curve_release():
    tg = np.full(12, 0.5)
    r, res = mk([1], [100.0], rule=RULE_TARGET, target_frac=tg, relax_steps=4.0,
                init_frac=0.9)
    op(res, 0.0)
    assert float(res.last['release']) == pytest.approx((90 - 50) / 4)


def test_hanasaki_schedule_hand_cases():
    I = np.array([[10, 12, 14, 16, 18, 20, 18, 16, 14, 12, 10, 8.0]])
    Dm = np.array([[0, 0, 5, 10, 20, 30, 20, 10, 5, 0, 0, 0.0]])
    Iy, Dy = I.mean(), Dm.mean()
    cap = 0.85 * 0 + 0.85 * 1.0 * Iy * 365.25 * 86400 * 2.0     # c = 1.7
    for irr, ex in ((False, np.full(12, Iy)),
                    (True, Iy - Dy + Dm[0])):
        r, res = mk([1], [cap], irrigation=[irr], inflow_clim=I, demand_clim=Dm,
                    init_frac=0.85 / 0.85 * 0.85)
        k = float(res.storage) / (0.85 * cap)
        np.testing.assert_allclose(res.sched[0].numpy(), k * ex, rtol=1e-12)
    # D_y > I_y branch (A.2) and small reservoir c < 0.5
    D2 = Dm * 8
    cap2 = 0.2 * Iy * 365.25 * 86400
    r, res = mk([1], [cap2], irrigation=[True], inflow_clim=I, demand_clim=D2,
                init_frac=0.5)
    D2y = D2.mean()
    Rp = Iy * D2[0] / D2y
    k = 0.5 / 0.85
    c = 0.2
    cc = (c / 0.5) ** 2
    np.testing.assert_allclose(res.sched[0].numpy(),
                               cc * k * Rp + (1 - cc) * I[0], rtol=1e-12)


def _documented_release(Iy, Qenv, Dy, Dm, irrigation=True):
    """R'_m as the module docstring states the Hanasaki rule (scalar)."""
    Ib = max(Iy - Qenv, 0.0)
    if not irrigation or Dy <= 0:
        return Qenv + Ib
    if Dy > Ib:
        return Qenv + Ib * Dm / Dy
    return Qenv + Ib + Dm - Dy


def test_hanasaki_release_branch_with_environmental_flow():
    # I_y = 10, Q_env = 3 -> I_b = 7; D_y = 8 > I_b, so the ratio branch
    # applies although D_y < I_y: 3 + 7 * 6 / 8.  Reading the threshold as
    # D_y >= I_y would give the other branch, 10 + 6 - 8 = 8.
    from torchvic.reservoir.system import hanasaki_release
    t = lambda v: torch.tensor(v, dtype=F64)
    r = hanasaki_release(t([[7.0]]), t([[8.0]]), t([[6.0]]), t([[3.0]]))
    assert float(r) == 8.25
    assert float(r) != 8.0


def test_hanasaki_release_matches_documented_formula():
    from torchvic.reservoir.system import hanasaki_release
    rows = [(Iy, Qe, Dy, Dm, irr)
            for Iy in (10.0, 4.0) for Qe in (0.0, 3.0, 12.0)
            for Dy in (0.0, 2.0, 4.0, 7.0, 8.0, 10.0, 12.0)
            for Dm in (0.0, 3.0, 6.0, 20.0) for irr in (True, False)]
    col = lambda i: torch.tensor([[r[i]] for r in rows], dtype=F64)
    Ib = (col(0) - col(1)).clamp(min=0)
    irr = torch.tensor([r[4] for r in rows])
    got = hanasaki_release(Ib, col(2), col(3), col(1), irr)[:, 0].numpy()
    want = np.array([_documented_release(*r) for r in rows])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13)
    # Q_env = 0: the formula of Hanasaki et al. (2006) as published
    for (Iy, Qe, Dy, Dm, ir), g in zip(rows, got):
        if Qe == 0.0 and ir and Dy > 0:
            paper = Iy * Dm / Dy if Dy >= Iy else Iy + Dm - Dy
            assert g == pytest.approx(paper, rel=1e-12, abs=1e-13)


def test_hanasaki_schedule_with_environmental_flow():
    # engine path: I_y = 10, Q_env = 3, D_y = 8 (I_b = 7 < D_y): month with
    # D_m = 6 releases k (3 + 7 * 6 / 8) = 8.25 k
    I = np.full((1, 12), 10.0)
    Dm = np.array([[2, 4, 6, 8, 10, 12, 14, 12, 10, 8, 6, 4.0]])
    assert Dm.mean() == 8.0
    cap = 0.85 * 10.0 * 365.25 * 86400 * 2.0                    # c = 1.7
    r, res = mk([1], [cap], irrigation=[True], q_env=[3.0], inflow_clim=I,
                demand_clim=Dm, init_frac=0.85)
    k = float(res.storage) / (0.85 * cap)
    want = k * np.array([_documented_release(10.0, 3.0, 8.0, d) for d in Dm[0]])
    np.testing.assert_allclose(res.sched[0].numpy(), want, rtol=1e-12)
    assert res.sched[0, 2].item() == pytest.approx(8.25 * k, rel=1e-12)


def test_hanasaki_learns_climatology_online_then_operates():
    r, res = mk([1], [1e9], rule=RULE_HANASAKI, init_frac=0.5)
    assert not bool((res.n_years > 0).all())
    for m in range(13):
        res.new_month(m % 12, 2000)
        for _ in range(3):
            op(res, 10.0 * DT)
    assert bool((res.n_years > 0).all())
    # passthrough before the year is learned, scheduled release after
    assert float(res.sched.abs().sum()) > 0


def _learn(res, start, inflow, dem, m=0):
    """Step a learning reservoir (3 steps a month, calendar month `start + m`
    first) until its climatology is complete.  Returns the month index at
    which that happened, the storage before it and the calendar month."""
    while True:
        cal = (start + m) % 12
        S = float(res.storage[0])
        res.new_month(cal, 2000 + (start + m) // 12)
        if bool((res.n_years > 0).all()) or m >= 30:
            return m, S, cal
        for _ in range(3):
            op(res, inflow[cal] * DT, request=dem[cal] * DT)
        m += 1


def _check_first_plan(res, done, S, cal, inflow, dem, cap, q_env):
    assert done == 12
    Iy, Dy = inflow.mean(), dem.mean()
    k = min(S / (0.85 * cap), 1 / 0.85)
    want = k * np.array([_documented_release(Iy, q_env, Dy, d) for d in dem])
    np.testing.assert_allclose(res.sched[0].numpy(), want, rtol=1e-12)
    assert int(res.op_month[0]) == (int(np.argmin(np.cumsum(inflow - Iy))) + 1) % 12
    # the very next step follows the schedule: rule release above Q_env
    op(res, inflow[cal] * DT, request=dem[cal] * DT)
    assert float(res.last['release']) / DT == pytest.approx(
        max(want[cal] - q_env, 0.0), rel=1e-12)


@pytest.mark.parametrize('q_env', [0.0, 5.0])
@pytest.mark.parametrize('start', [0, 2, 5])
def test_learned_climatology_is_planned_when_it_completes(start, q_env):
    """Online learning: the first real schedule is planned in the month the
    twelfth monthly mean closes, whatever the calendar month and Q_env, and
    the first operational year starts at the month after the minimum of the
    learned inflow anomaly (not at a month left over from an empty plan)."""
    cap = 1e9
    inflow = 4.0 + np.arange(12)                 # m3/s by calendar month
    dem = 2.0 + 0.5 * np.arange(12)
    r, res = mk([1], [cap], rule=RULE_HANASAKI, irrigation=[True],
                init_frac=0.5, q_env=np.array([q_env]))
    done, S, cal = _learn(res, start, inflow, dem)
    _check_first_plan(res, done, S, cal, inflow, dem, cap, q_env)


@pytest.mark.parametrize('q_env', [0.0, 5.0])
def test_a_learning_reservoir_has_no_operational_year_month(q_env):
    """-1 means that no schedule has been planned.  The reset does not plan
    from an empty climatology (that left month 1, a start month that looked
    real), and nothing plans while a month is still missing."""
    inflow = 4.0 + np.arange(12)
    dem = 2.0 + 0.5 * np.arange(12)
    r, res = mk([1], [1e9], rule=RULE_HANASAKI, irrigation=[True],
                init_frac=0.5, q_env=np.array([q_env]))
    assert int(res.op_month[0]) == -1
    for m in range(12):
        res.new_month(m, 2000)
        assert not bool((res.n_years > 0).all())
        assert int(res.op_month[0]) == -1
        for _ in range(3):
            op(res, inflow[m] * DT, request=dem[m] * DT)
    res.new_month(0, 2001)                       # the twelfth mean closes
    assert bool((res.n_years > 0).all())
    assert int(res.op_month[0]) >= 0


@pytest.mark.parametrize('q_env', [0.0, 5.0])
@pytest.mark.parametrize('start', [0, 2, 5])
def test_a_state_saved_mid_learning_by_the_previous_release_plans_on_completion(
        start, q_env):
    """The previous release planned once from the empty climatology at reset
    and kept the month that plan left (1) while learning, never -1.  A state
    in that format, loaded half way through the learning, must plan the first
    real schedule in the month the climatology completes, as a fresh run does
    (a restart from a yearly chunk end must not wait for the stale month)."""
    cap = 1e9
    inflow = 4.0 + np.arange(12)
    dem = 2.0 + 0.5 * np.arange(12)
    kw = dict(rule=RULE_HANASAKI, irrigation=[True], init_frac=0.5,
              q_env=np.array([q_env]))
    r, old = mk([1], [cap], **kw)
    # the reset of the previous release: an empty-climatology plan for all
    old._plan(torch.ones(1, dtype=torch.bool))
    old._refresh(0)
    assert int(old.op_month[0]) == 1
    for m in range(6):                           # learning, no schedule planned
        cal = (start + m) % 12
        old.new_month(cal, 2000 + (start + m) // 12)
        for _ in range(3):
            op(old, inflow[cal] * DT, request=dem[cal] * DT)
    sd = old.state_dict()
    assert int(sd['op_month'][0]) == 1           # legacy format
    assert not bool((sd['n_years'] > 0).all())   # still learning
    r, res = mk([1], [cap], **kw)
    res.load_state_dict(sd)
    done, S, cal = _learn(res, start, inflow, dem, m=6)
    _check_first_plan(res, done, S, cal, inflow, dem, cap, q_env)


def test_loading_a_state_keeps_the_month_of_a_complete_climatology():
    """Only a reservoir still learning has its operational-year month reset on
    load; a complete climatology keeps the month it was planned with."""
    clim = 4.0 + np.arange(12)
    r, res = mk([1, 3], [1e9, 1e9], rule=RULE_HANASAKI, irrigation=[True, True],
                init_frac=0.5, q_env=np.array([5.0, 5.0]))
    res.n_years[0] += 1                          # dam 0: complete, dam 1: empty
    res.clim_in[0] = torch.as_tensor(clim)
    res.clim_dem[0] = torch.as_tensor(0.5 * clim)
    res._plan(res.n_years.gt(0).all(1))
    sd = res.state_dict()
    m0 = int(sd['op_month'][0])
    assert m0 == (int(np.argmin(np.cumsum(clim - clim.mean()))) + 1) % 12
    sd['op_month'][1] = 1                        # legacy value of an empty dam
    r, res = mk([1, 3], [1e9, 1e9], rule=RULE_HANASAKI, irrigation=[True, True],
                init_frac=0.5, q_env=np.array([5.0, 5.0]))
    res.load_state_dict(sd)
    assert res.op_month.tolist() == [m0, -1]


# -- coupling with the router --------------------------------------------------
def drive(r, res, nt=60, seed=0, request=True, evap=True, month_len=10):
    g = np.random.default_rng(seed)
    runoff = torch.as_tensor(g.random((nt, 15)) * 40 + 5)
    q = []
    for t in range(nt):
        if t % month_len == 0:
            res.new_month((t // month_len) % 12, 2000 + t // (12 * month_len))
        req = torch.as_tensor(g.random(res.R) * 3e6) if request else None
        ev = torch.as_tensor(np.full(res.R, 0.004)) if evap else None
        qq, _ = res.step(runoff[t], request=req, evap=ev)
        q.append(qq.clone())
    return torch.stack(q)


def _params(**kw):
    return dict(site=np.arange(3), capacity=[4e8, 6e8, 3e8], dead=[2e7, 0, 1e7],
                q_env=[1.0, 0.5, 0.0], irrigation=[True, False, True],
                rule=[RULE_HANASAKI, RULE_TARGET, RULE_HANASAKI],
                target_frac=np.full((3, 12), 0.4), relax_steps=5,
                area_max=[3e7, 5e7, 2e7], init_frac=0.3,
                inflow_clim=np.full((3, 12), 20.0), demand_clim=np.full((3, 12), 10.0),
                **kw)


def build3():
    net, r = make([1, 3, 2])           # 3 is below 1: dams in series
    return r, Reservoirs(ReservoirParams(**_params()), r)


def test_conservation_with_router_to_float64():
    r, res = build3()
    drive(r, res, nt=60)
    bal = r.balance()
    scale = float(r.in_runoff.max())
    assert float(bal.abs().max()) / scale < 1e-13
    # whole system at the outlet node 0: runoff in = out + ring + dS + evap + use
    c = res.cum
    dS = float((res.storage - res.init_frac * res.cap).sum())
    lhs = float(r.in_runoff[0])
    rhs = (float(r.out[0]) + float(r.ring[:, 0].sum() * DT) + dS
           + float(c['evap'].sum()) + float(c['withdrawn'].sum()))
    assert abs(lhs - rhs) / lhs < 1e-13
    assert float(res.volume_balance().abs().max()) / 1e8 < 1e-13
    assert float(c['residual'].abs().max()) / 1e8 < 1e-13
    assert float(c['withdrawn'].sum()) > 0 and float(c['evap'].sum()) > 0
    assert float((res.storage > res.cap + 1e-6).sum()) == 0
    assert bool((res.storage >= res.dead - 1e-6).all())


def test_spill_reaches_downstream():
    net, r = make([1])
    res = Reservoirs(ReservoirParams(site=[0], capacity=[1e6], rule=RULE_TARGET,
                                     target_frac=np.ones(12), relax_steps=1e300,
                                     init_frac=1.0), r)
    drive(r, res, nt=20, request=False, evap=False)
    assert float(res.cum['spill'].sum()) > 0
    assert float(res.cum['release'].sum()) < 1e-200
    assert float(res.storage) == 1e6
    assert abs(float(r.balance().abs().max())) / float(r.in_runoff.max()) < 1e-13
    # storage full and no release: everything arriving at the site continues
    assert float(res.cum['spill']) == pytest.approx(float(res.cum['inflow']), rel=1e-13)


def test_inactive_reservoir_is_transparent():
    net, r = make([1, 3])
    p = ReservoirParams(site=[0, 1], capacity=[1e8, 1e8], build_year=[3000, 3000])
    res = Reservoirs(p, r)
    q = drive(r, res, nt=30, request=False, evap=False)
    s0 = res.storage.clone()
    net, r2 = make([1, 3])
    outs = []
    g = np.random.default_rng(0)
    runoff = torch.as_tensor(g.random((30, 15)) * 40 + 5)
    for t in range(30):
        outs.append(r2.step(runoff[t])[0])
    ref = torch.stack(outs)
    assert float((q - ref).abs().max()) / float(ref.max()) < 1e-13
    assert torch.equal(res.storage, s0)


def test_restart_equality(tmp_path):
    r, res = build3()
    full = drive(r, res, nt=60, seed=4)
    # same run in two halves, checkpoint mid-month at step 25
    r2, res2 = build3()
    g = np.random.default_rng(4)
    # reproduce drive() exactly: same draw order (runoff first, then per-step req)
    runoff = torch.as_tensor(g.random((60, 15)) * 40 + 5)
    reqs = [torch.as_tensor(g.random(3) * 3e6) for _ in range(60)]
    ev = torch.as_tensor(np.full(3, 0.004))

    def run(r_, s_, a, b):
        out = []
        for t in range(a, b):
            if t % 10 == 0:
                s_.new_month((t // 10) % 12, 2000)
            out.append(s_.step(runoff[t], request=reqs[t], evap=ev)[0].clone())
        return out

    first = run(r2, res2, 0, 25)
    r2.save(tmp_path / 'r.pt'); res2.save(tmp_path / 's.pt')
    r3, res3 = build3()
    r3.load(tmp_path / 'r.pt'); res3.load(tmp_path / 's.pt')
    rest = run(r3, res3, 25, 60)
    assert torch.equal(torch.stack(first + rest), full)
    for k in ('storage', 'sched', 'clim_in', 'k', 'month'):
        assert torch.equal(getattr(res3, k), getattr(res, k))
    assert torch.equal(r3.ring, r.ring)


def test_batched_equals_scalar_loop():
    """[R] batch equals one-reservoir-at-a-time application of the same arithmetic."""
    g = np.random.default_rng(1)
    R = 40
    net, r = make(list(range(1, 15)) , 15)
    sites = np.arange(14)
    kw = dict(site=sites, capacity=g.random(14) * 100 + 50, dead=g.random(14) * 10,
              q_env=g.random(14) * 1e-4, rule=RULE_TARGET,
              target_frac=g.random((14, 12)), relax_steps=3.0,
              init_frac=g.random(14), area_max=g.random(14) * 5, area_exp=1.3)
    res = Reservoirs(ReservoirParams(**kw), r)
    ref = []
    for i in range(14):
        n2, r2 = make([1 + i], 15)
        one = {k: (v[i:i + 1] if isinstance(v, np.ndarray) and k != 'site' else v)
               for k, v in kw.items()}
        one['site'] = np.array([0])
        ref.append(Reservoirs(ReservoirParams(**one), r2))
    for _ in range(6):
        I = torch.as_tensor(g.random(14) * 30)
        rq = torch.as_tensor(g.random(14) * 10)
        ev = torch.as_tensor(g.random(14) * 0.1)
        d = res.operate_all(I, rq, ev)
        for i in range(14):
            di = ref[i].operate_all(I[i:i + 1], rq[i:i + 1], ev[i:i + 1])
            assert float(di) == float(d[i])
            assert float(ref[i].storage) == float(res.storage[i])


def test_timing_1000_reservoirs():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n = 4000
    net = tree_net(n, 20000.0)
    sites = np.arange(1, 1001) * 3                  # 1000 distinct cells
    r, info = rn.build_step_router(net, [0], np.full(n, 4e7), DT,
                                   site_cells=sites, device=dev)
    R = len(sites)
    res = Reservoirs(ReservoirParams(site=np.arange(R), capacity=np.full(R, 1e9),
                                     rule=RULE_TARGET, target_frac=np.full((R, 12), 0.5),
                                     relax_steps=10.0, area_max=np.full(R, 1e7)), r)
    runoff = torch.rand(n, dtype=F64, device=dev) * 20
    req = torch.rand(R, dtype=F64, device=dev) * 1e5
    ev = torch.full((R,), 0.003, dtype=F64, device=dev)
    if dev == 'cuda':
        # graph replay equals eager stepping on the same state
        r.reset(); res.reset()
        for _ in range(3):
            res.step(runoff, request=req, evap=ev)
        sd, rsd = res.state_dict(), r.state_dict()
        eager = res.step(runoff, request=req, evap=ev)[0].clone()
        res.load_state_dict(sd); r.load_state_dict(rsd)
        replay = res.capture(runoff, req, ev, warmup=1)
        res.load_state_dict(sd); r.load_state_dict(rsd)
        assert torch.equal(replay(), eager)
        f = replay
    else:
        f = lambda: res.step(runoff, request=req, evap=ev)
    for _ in range(3):
        f()
    if dev == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        f()
    if dev == 'cuda':
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 50 * 1e3
    print(f'1000 reservoirs, {len(r.levels)} router levels, {dev}: {ms:.3f} ms/step')
    assert float(r.balance().abs().max()) / float(r.in_runoff.max()) < 1e-12
    if dev == 'cuda':
        assert ms < (1.0 if 'H200' in torch.cuda.get_device_name() else 3.0)


def test_prescribed_climatologies_keep_their_own_weight():
    """Prescribing only the inflow (or only the demand) climatology must not
    bias the other: each average carries its own count of years."""
    I = np.full(12, 10.0)
    for kw, key in ((dict(inflow_clim=I, clim_years=10.0), 'dem'),
                    (dict(demand_clim=np.full(12, 2.0), clim_years=5.0), 'dem')):
        r, res = mk([1], [1e9], rule=RULE_HANASAKI, irrigation=[True], init_frac=0.5, **kw)
        for m in range(2):
            res.new_month(m, 2000)
            for _ in range(3):
                op(res, 10.0 * DT, request=4.0 * DT)
        res.new_month(2, 2000)
        if 'inflow_clim' in kw:      # demand learned from nothing: first year is the observation
            assert abs(res.clim_dem[0, 0].item() - 4.0) < 1e-9
        else:                        # prescribed 2.0 with weight 5, one observation of 4.0
            assert abs(res.clim_dem[0, 0].item() - (2.0 * 5 + 4.0) / 6) < 1e-9
