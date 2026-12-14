"""A negative baseflow is taken out of the bottom layer's reported evaporation.

runoff.c:349-352 closes the step with

    if (baseflow[fidx] < 0) { layer[lindex].evap += baseflow[fidx];
                              baseflow[fidx] = 0; }

The ARNO block takes the water the bottom layer lacks back out of the
baseflow (:308-314), so a layer asked for more than it holds ends the step
with a negative baseflow sum. VIC sets the baseflow to zero and lowers the
layer's evaporation by the same amount, and put_data.c:598 reports that
layer evaporation in OUT_EVAP. The moisture is not touched by it: the
trajectory is the same with or without the adjustment, but the reported
evaporation and with it OUT_WATER_ERROR are not.

  * the column closes its own water balance once the reduction is counted
    (no compiler needed);
  * the reduction is VIC's, call for call, against runoff() compiled from
    pristine VIC 5.1.0 -- one frost area and two, the second being where the
    reduction is not weighted by the area fraction;
  * through basin.simulate, in water-balance and in full-energy mode, the
    reported evaporation carries it and the water error closes up to the
    evaporation VIC withholds, which is the one inconsistency left;
  * with frost areas the basin row is the cover-weighted sum of the areas'
    own reductions as runoff.c adds them;
  * the gradient of the reported evaporation (demand minus reduction) is the
    demand's where nothing is reduced, including a column dried exactly to
    its floor, and the compiled column step gives the eager gradient
    (energy.enable_compile detaches every diagnostic but this one).
"""
import copy
import csv
import os
import shutil
import subprocess

import pytest
import torch

import _paths  # noqa: E402

from torchvic.core import column  # noqa: E402
from torchvic.model import basin  # noqa: E402

from test_spatial_snow import KW, _case  # noqa: E402

D = torch.float64
ORACLE = _paths.oracle('ref_soil')

MAXM = [15.4420, 46.3270, 154.4250]


def _soil(n, runoff_steps_per_day=24, model_steps_per_day=24, resid=0.0):
    """The column ref_soil.c's init_soil() sets up, batched n times."""
    one = torch.ones(n, dtype=D)
    return column.SoilParams(
        b_infilt=0.2 * one, Ds=0.02 * one, Dsmax=10.0 * one, Ws=0.9 * one,
        c=2.0 * one,
        expt=torch.full((n, 3), 14.660, dtype=D),
        Ksat=torch.full((n, 3), 1257.0959, dtype=D),
        max_moist=torch.tensor([MAXM] * n, dtype=D),
        resid_moist=torch.full((n, 3), resid, dtype=D),
        runoff_steps_per_day=runoff_steps_per_day,
        model_steps_per_day=model_steps_per_day)


def _oracle(mode):
    if not os.path.isfile(ORACLE):
        pytest.skip('oracle not built: %s' % ORACLE)
    r = subprocess.run([ORACLE, mode], capture_output=True, text=True)
    if r.returncode == 2 and 'unknown mode' in r.stderr:
        pytest.skip('%s predates the %s mode; rebuild it with '
                    'tests/oracle/build_ref_soil.sh' % (ORACLE, mode))
    r.check_returncode()
    body = [ln for ln in r.stdout.splitlines() if not ln.startswith('#')]
    return [{k: float(v) for k, v in row.items()}
            for row in csv.DictReader(body)]


def _col(rows, *names):
    return torch.tensor([[r[k] for k in names] for r in rows], dtype=D)


# ---------------------------------------------------------------- column --

def test_the_column_balance_closes_once_the_reduction_is_counted():
    """P - (E_reported - withheld - reduced) - R - B - dS = 0 for every
    state and demand, including demands the layers cannot meet, and the
    reduction is positive exactly where the column asked the bottom layer for
    more than it held."""
    g = torch.Generator().manual_seed(20260101)
    n = 600
    sp = _soil(n, model_steps_per_day=8, resid=2.0)
    mm = sp.max_moist
    state = 2.0 + torch.rand(n, 3, generator=g, dtype=D) * (mm - 2.0)
    # a third of the rows start the bottom layer within a few mm of residual
    dry = torch.rand(n, generator=g, dtype=D) < 0.35
    state[:, 2] = torch.where(dry, 2.0 + 6.0 * torch.rand(
        n, generator=g, dtype=D), state[:, 2])
    evap = torch.rand(n, 3, generator=g, dtype=D) * torch.tensor(
        [8.0, 8.0, 40.0], dtype=D)
    evap[::25] = -evap[::25] * 0.1          # some condensation
    ppt = torch.where(torch.rand(n, generator=g, dtype=D) < 0.5,
                      torch.zeros(n, dtype=D),
                      torch.rand(n, generator=g, dtype=D) * 30.0)
    new, ro, bf, dg = column.step(state, ppt, evap, sp, diagnostics=True)
    red = dg['evap_reduced']
    assert float(red.min()) >= 0.0
    assert int((red > 0).sum()) > 20, int((red > 0).sum())
    assert int((red == 0).sum()) > 20
    # a reduction without a baseflow shortfall behind it is impossible
    assert float(bf[red > 0].max()) == 0.0
    reported = evap.sum(-1) - red
    applied = reported - dg['evap_withheld']
    err = ppt - applied - ro - bf - (new.sum(-1) - state.sum(-1))
    assert float(err.abs().max()) < 1e-9, float(err.abs().max())
    # and without it the same column is open by exactly the reduction
    open_ = ppt - (evap.sum(-1) - dg['evap_withheld']) - ro - bf \
        - (new.sum(-1) - state.sum(-1))
    assert float((open_ + red).abs().max()) < 1e-9
    assert float(open_.abs().max()) > 1.0


def test_the_reduction_leaves_the_trajectory_alone():
    """Only the reported evaporation changes: the moisture, runoff and
    baseflow are what they were with the adjustment ignored."""
    sp = _soil(1)
    state = torch.tensor([[7.0, 20.0, 5.0]], dtype=D)
    evap = torch.tensor([[0.0, 0.0, 30.0]], dtype=D)
    ppt = torch.zeros(1, dtype=D)
    a = column.step(state, ppt, evap, sp)
    b = column.step(state, ppt, evap, sp, diagnostics=True)
    for x, y in zip(a, b[:3]):
        assert torch.equal(x, y)
    assert float(b[2]) == 0.0
    assert float(b[3]['evap_reduced']) > 24.0


def test_the_reduction_is_gradient_safe():
    sp = _soil(1)
    state = torch.tensor([[7.0, 20.0, 5.0]], dtype=D)
    evap = torch.tensor([[0.0, 0.0, 30.0]], dtype=D, requires_grad=True)
    _, _, _, dg = column.step(state, torch.zeros(1, dtype=D), evap, sp,
                              diagnostics=True)
    dg['evap_reduced'].sum().backward()
    assert torch.isfinite(evap.grad).all()
    # the part of the demand the layer cannot meet is all reduction
    assert float(evap.grad[0, 2]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize('resid', [0.0, 2.0])
@pytest.mark.parametrize('demand', [0.0, 1.5])
def test_a_column_dried_to_its_floor_keeps_the_gradient_of_the_demand(
        resid, demand):
    """Every layer exactly at residual, no rain: the baseflow sum is exactly
    0, the tie of the reduction. Nothing is taken out of the layers and nothing
    is reduced, so the reported evaporation is the demand: its gradient is 1
    with respect to the demand of each layer and 0 with respect to the
    moisture. (clamp(min=0) passes the gradient 1 at the tie and gave
    [-3, -1, 0] and [4, 2, 1] on this column at resid 0.)"""
    sp = _soil(1, resid=resid)
    state = torch.full((1, 3), resid, dtype=D, requires_grad=True)
    evap = torch.full((1, 3), demand, dtype=D, requires_grad=True)
    _, _, bf, dg = column.step(state, torch.zeros(1, dtype=D), evap, sp,
                               diagnostics=True)
    assert float(bf) == 0.0 and float(dg['evap_reduced']) == 0.0
    reported = evap.sum(-1) - dg['evap_reduced']
    g_demand, g_state = torch.autograd.grad(reported.sum(), [evap, state])
    assert g_demand.tolist() == [[1.0, 1.0, 1.0]]
    assert g_state.tolist() == [[0.0, 0.0, 0.0]]


def _reported_evaporation_gradients(sp, state, evap, ppt):
    """d(evap.sum(-1) - evap_reduced)/d(demand, moisture, expt), summed over
    the rows (which are independent), through whatever column.step is now."""
    state = state.clone().requires_grad_(True)
    evap = evap.clone().requires_grad_(True)
    expt = sp.expt.clone().requires_grad_(True)
    sp = copy.copy(sp)
    sp.expt = expt
    _, _, _, dg = column.step(state, ppt, evap, sp, diagnostics=True)
    reported = evap.sum(-1) - dg['evap_reduced']
    g = torch.autograd.grad(reported.sum(), [evap, state, expt],
                            allow_unused=True)
    return reported.detach(), tuple(
        torch.zeros_like(x) if y is None else y
        for x, y in zip((evap, state, expt), g))


@pytest.mark.skipif(not (shutil.which('g++') or shutil.which('clang++')),
                    reason='torch.compile on the CPU needs a C++ compiler')
def test_the_compiled_column_gives_the_reported_evaporation_the_eager_gradient():
    """energy.enable_compile() compiles column.step and returns its
    diagnostics detached; 'evap_reduced' is exempt because the reported
    evaporation subtracts it. Detached, the compiled gradient was that of
    the demand (1.0 at the bottom layer of an over-asked column) where eager's
    is 0.0, with identical values. Row 0 is that column, row 1 the tie of the
    floor, the rest random states and demands with expt from 3 to 30."""
    from torchvic.core import energy
    g = torch.Generator().manual_seed(20260214)
    n = 40
    sp = _soil(n, model_steps_per_day=8, resid=2.0)
    sp.expt = 3.0 + 27.0 * torch.rand(n, 3, generator=g, dtype=D)
    mm = sp.max_moist
    state = 2.0 + torch.rand(n, 3, generator=g, dtype=D) * (mm - 2.0)
    state[:, 2] = torch.where(torch.rand(n, generator=g, dtype=D) < 0.5,
                              2.0 + 6.0 * torch.rand(n, generator=g, dtype=D),
                              state[:, 2])
    evap = torch.rand(n, 3, generator=g, dtype=D) * torch.tensor(
        [8.0, 8.0, 40.0], dtype=D)
    ppt = torch.where(torch.rand(n, generator=g, dtype=D) < 0.5,
                      torch.zeros(n, dtype=D),
                      torch.rand(n, generator=g, dtype=D) * 30.0)
    state[0] = torch.tensor([7.0, 20.0, 5.0], dtype=D)
    evap[0] = torch.tensor([0.0, 0.0, 30.0], dtype=D)
    ppt[0] = 0.0
    state[1] = 2.0
    evap[1] = 1.5
    ppt[1] = 0.0

    eager_step = column.step
    want_val, want = _reported_evaporation_gradients(sp, state, evap, ppt)
    try:
        energy.enable_compile(True)
        assert column.step is not eager_step
        val, got = _reported_evaporation_gradients(sp, state, evap, ppt)
    finally:
        energy.enable_compile(False)
    assert column.step is eager_step

    # the over-asked bottom layer: all of its demand is reduction
    assert float(want[0][0, 2]) == 0.0 and float(got[0][0, 2]) == 0.0
    # the tie of the floor
    assert got[0][1].tolist() == [1.0, 1.0, 1.0]
    assert got[1][1].tolist() == [0.0, 0.0, 0.0]
    # the whole batch, demand, moisture and expt, finite and equal to eager's
    for name, a, b in zip(('demand', 'moisture', 'expt'), got, want):
        assert torch.isfinite(a).all(), name
        assert float((a - b).abs().max()) <= 1e-11 * float(b.abs().max()), \
            (name, float((a - b).abs().max()))
    assert float((val - want_val).abs().max()) <= 1e-11 * float(
        want_val.abs().max())


# ---------------------------------------------------------------- VIC --

@pytest.mark.reference
def test_the_reduction_is_vics_one_frost_area():
    rows = _oracle('negbf')
    assert len(rows) >= 8
    nred = 0
    for r in rows:
        steps = int(r['model_steps'])
        sp = _soil(1, model_steps_per_day=steps)
        state = _col([r], 'moist0', 'moist1', 'moist2')
        evap = _col([r], 'evap0', 'evap1', 'evap2')
        ppt = _col([r], 'ppt')[:, 0]
        new, ro, bf, dg = column.step(state, ppt, evap, sp, diagnostics=True)
        want_new = _col([r], 'new0', 'new1', 'new2')
        assert torch.allclose(new, want_new, rtol=1e-9, atol=1e-9), (r, new)
        assert float(ro) == pytest.approx(r['runoff'], abs=1e-9)
        assert float(bf) == pytest.approx(r['baseflow'], abs=1e-9)
        # VIC lowers the bottom layer's evaporation by the reduction and
        # touches no other layer's
        want_bottom = r['evap2'] - float(dg['evap_reduced'])
        assert want_bottom == pytest.approx(r['out_evap2'], abs=1e-9), r
        assert r['evap0'] == r['out_evap0'] and r['evap1'] == r['out_evap1']
        nred += float(dg['evap_reduced']) > 0.0
    # the cases that are meant to bite do, and the controls do not
    assert nred >= 5, nred
    assert any(float(r['baseflow']) > 0.0 and r['evap2'] == r['out_evap2']
               for r in rows)


@pytest.mark.reference
def test_the_reduction_is_vics_two_frost_areas():
    """runoff.c adds each area's own negative baseflow to the layer's
    evaporation as it is, while the cell's baseflow, runoff and moisture are
    weighted by the area fractions. VIC's number, reproduced."""
    rows = _oracle('negbf_frost')
    assert len(rows) == 3
    nred = 0
    for r in rows:
        f0 = r['fract0']
        fract = [f0, 1.0 - f0]
        sp = _soil(1)
        state = _col([r], 'moist0', 'moist1', 'moist2')
        ice = torch.tensor([[[r['ice00'], r['ice01']],
                             [r['ice10'], r['ice11']],
                             [r['ice20'], r['ice21']]]], dtype=D)
        demand = _col([r], 'evap0', 'evap1', 'evap2')
        per_area = column.distribute_evap_frost(demand, state, ice, sp,
                                                fract)
        moist = torch.zeros_like(state)
        base = torch.zeros(1, dtype=D)
        red = torch.zeros(1, dtype=D)
        for i, w in enumerate(fract):
            m, ro, bf, dg = column.step(
                state, torch.zeros(1, dtype=D), per_area[..., i], sp,
                diagnostics=True, ice=ice[..., i])
            moist = moist + m * w
            base = base + bf * w
            red = red + dg['evap_reduced']
        assert torch.allclose(moist, _col([r], 'new0', 'new1', 'new2'),
                              rtol=1e-9, atol=1e-9), (r, moist)
        assert float(base) == pytest.approx(r['baseflow'], abs=1e-9)
        assert r['evap2'] - float(red) == pytest.approx(r['out_evap2'],
                                                        abs=1e-9), r
        nred += float(red) > 0.0
    assert nred >= 1


# ---------------------------------------------------------------- basin --

def _dry_bottom(full_energy, **extra):
    """One cell, two tiles, the two upper layers at residual and the bottom
    layer a hair above it, no rain, and a wilting point below the bottom
    layer's residual: the roots ask the bottom layer for more than it holds.
    The weather is test_spatial_snow's case, held at 12 C."""
    b, atm, p, sp, m, spd = _case(n_steps=96)
    sp.resid_moist = torch.tensor([[10.0, 10.0, 100.0]], **KW)
    # a wilting point (30 mm) below the bottom layer's residual (100 mm), so
    # the roots are allowed to ask the layer for water it does not have
    p['w_wilt'] = torch.tensor(0.05, **KW)
    p['w_crit'] = torch.tensor(0.2, **KW)
    atm['tair'] = torch.full_like(atm['tair'], 12.0)
    atm['tmax'] = atm['tair'] + 2.0
    atm['tmin'] = atm['tair'] - 2.0
    atm['prcp'] = torch.zeros_like(atm['prcp'])
    return dict(batch=b, atm=atm, p=p, soil_params=sp, mosaic=m,
                steps_per_day=spd,
                init_moist=torch.tensor([[10.0, 10.0, 100.001]], **KW),
                full_energy=full_energy, **extra)


@pytest.mark.parametrize('full_energy', [False, True])
def test_the_reported_evaporation_carries_the_reduction(full_energy):
    """The water error is what the evaporation withheld from the upper
    layers leaves open -- the inconsistency VIC keeps -- and nothing else."""
    kw = _dry_bottom(full_energy)
    seen = []
    real = column.step

    def spy(*a, **k):
        r = real(*a, **k)
        if k.get('diagnostics') and 'evap_reduced' in r[3]:
            seen.append(float(r[3]['evap_reduced'].sum()))
        return r
    column.step = spy
    try:
        out = basin.simulate(**kw)
    finally:
        column.step = real
    err = out['water_error']
    withheld = out['evap_withheld']
    assert float(withheld.sum()) > 0.1
    assert float((err + withheld).abs().max()) < 1e-9, float(
        (err + withheld).abs().max())
    # and the closure is not an empty one: the column did take evaporation
    # back out of the bottom layer's report
    assert sum(seen) > 0.01, sum(seen)


@pytest.mark.parametrize('full_energy', [False, True])
def test_frost_areas_add_their_own_reduction_unweighted(full_energy):
    """With frost areas the reduction a tile takes off OUT_EVAP is the sum
    of its areas' own, as runoff.c:349-352 adds them, and the cell takes the
    cover-weighted sum over tiles. Measured against the same run with every
    reduction zeroed, the state being the same in both."""
    def run(zero):
        kw = _dry_bottom(full_energy, frozen_soil=True, n_frost=3)
        sp = kw['soil_params']
        sp.bubble = torch.full((1, 3), 30.0, **KW)
        sp.fs_active = torch.ones(1, dtype=torch.bool, device=KW['device'])
        sp.thermal['avg_temp'] = torch.full((1,), -6.0, **KW)
        sp.frost_slope = torch.full((1,), 4.0, **KW)
        rec = []
        real = column.step

        def spy(*a, **k):
            r = real(*a, **k)
            if not k.get('diagnostics'):
                return r
            rec.append(r[3]['evap_reduced'].detach().clone())
            if zero:
                r[3]['evap_reduced'] = torch.zeros_like(r[3]['evap_reduced'])
            return r
        column.step = spy
        try:
            out = basin.simulate(**kw)
        finally:
            column.step = real
        return out, rec, kw['mosaic'].cv

    base, rec0, cv = run(zero=True)
    fixed, rec, _ = run(zero=False)
    n_steps = fixed['et'].shape[0]
    n_tiles = cv.shape[1]
    assert len(rec) == 3 * n_steps, (len(rec), n_steps)
    got = torch.stack([sum(rec[3 * t:3 * t + 3]).view(1, n_tiles)
                       for t in range(n_steps)])
    want = (got * cv.unsqueeze(0)).sum(-1)
    assert float(want.sum()) > 0.001, float(want.sum())
    assert torch.equal(base['soil_liq'], fixed['soil_liq'])
    assert torch.allclose(base['et'] - fixed['et'], want, rtol=0.0,
                          atol=1e-12)
