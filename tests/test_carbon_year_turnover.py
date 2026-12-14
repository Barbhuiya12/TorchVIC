"""CARBON's turnover of the annual net primary production at 1 January.

VIC 5.1.0 rolls the running annual NPP into last year's inside vic_run:

    if (dmy->day_in_year == 1) {          // vic_run.c:274-277
        veg_var->AnnualNPPPrev = veg_var->AnnualNPP;
        veg_var->AnnualNPP = 0;
    }

and the drivers call vic_run once per model step with that step's date, so
with N steps a day the roll runs N times on 1 January, each time before that
step's NPP is added (surface_fluxes.c:1067-1070). With one step a day it is
the one turnover everybody expects; with N > 1 the previous year's total
survives only until the second step of 1 January, and the litterfall of the
whole year (soil_carbon_balance.c:149) is fed by the production of one step.

The oracle below is that C, transliterated. The NPP of every step is injected
(as a function of the step's air temperature, so that a run cut in pieces
sees the same series) to make the test independent of the photosynthesis
and to give it production of both signs.
"""
import datetime as dtm
import os
import sys

import pytest

torch = pytest.importorskip('torch')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from torchvic.core import carbon as _carbon          # noqa: E402
from torchvic.model import basin                     # noqa: E402
import test_state_carry as tsc                       # noqa: E402

#: 30 December to 3 January: the last two days of a year and three of the next
START = dtm.datetime(2007, 12, 30)
SEED_PREV = 120.0


@pytest.fixture
def injected_npp(monkeypatch):
    """_carbon_fluxes with its NPP replaced by a known series: positive when
    the step's air temperature is above 0.5 C, negative below (VIC adds only
    a positive NPP to the annual total), tile 1 at half of tile 0."""
    orig = basin._carbon_fluxes
    seen = []

    def spy(*a, **k):
        cf = orig(*a, **k)
        tair = a[8]['tair']                       # atm_t, this step's row
        w = torch.linspace(1.0, 0.5, cf['NPP'].shape[-1]).to(cf['NPP'])
        npp = (tair - 0.5).unsqueeze(-1).to(cf['NPP']) * 1e-6 * w
        seen.append(npp.clone())
        return dict(cf, NPP=npp)
    monkeypatch.setattr(basin, '_carbon_fluxes', spy)
    return seen


def _case(spd, days=5, start=START):
    kw, extra = tsc._synthetic(start, n_steps=days * spd, spd=spd)
    # a mostly-positive series, so that the production of one step is a
    # number that tells steps apart
    kw['atm']['tair'] = kw['atm']['tair'] + 3.0
    return kw, extra


def _vic_prev(npp, ydays, prev0, dt, annual0=None):
    """What soil_carbon_balance finds in AnnualNPPPrev at every step, and the
    running total after the last one: vic_run.c:274-277 at the top of every
    call, surface_fluxes.c:1067-1070 after the soil carbon step."""
    annual = torch.zeros_like(npp[0]) if annual0 is None else annual0.clone()
    prev = prev0.clone()
    seen = []
    for n, yday in zip(npp, ydays):
        if yday == 1:
            prev, annual = annual, torch.zeros_like(annual)
        seen.append(prev)
        annual = annual + torch.clamp(n, min=0.0) * _carbon.CONST_MWC \
            / 1000.0 * dt
    return torch.stack(seen), annual, prev


@pytest.mark.parametrize('spd', [1, 8])
def test_litterfall_follows_vics_turnover_on_every_step_of_1_january(
        spd, injected_npp):
    kw, extra = _case(spd)
    out = basin.simulate(**kw, full_energy=True, **extra)
    dt = 86400.0 / spd
    ydays = [d.timetuple().tm_yday for d in kw['batch'].dates]
    cv = kw['mosaic'].cv
    prev0 = torch.full_like(cv, SEED_PREV)
    prev, _, _ = _vic_prev(injected_npp, ydays, prev0, dt)
    want = (prev / (_carbon.CONST_DDAYS_PER_YEAR * _carbon.SEC_PER_DAY / dt)
            * cv).sum(-1)
    got = out['carbon_Litterfall'].reshape(-1)
    # the case is not vacuous: the year just ended produced. With one step a
    # day the one turnover is the whole story, the Prev of the first day
    # lasts; with eight, the first step has it and the year after does not.
    first = prev[ydays.index(1)]
    assert float(first.sum()) > 0.0
    assert float(prev[-1].sum()) > 0.0
    assert torch.allclose(first, prev[-1]) == (spd == 1)
    assert torch.allclose(got, want.reshape(-1), rtol=1e-12, atol=0.0), (
        '%d steps a day: litterfall after the turnover %.6e, VIC %.6e'
        % (spd, float(got[-1]), float(want[-1])))


def test_the_last_step_of_1_january_leaves_one_steps_production(
        injected_npp):
    """After the last of eight steps on 1 January, VIC's AnnualNPPPrev is
    the production of the step before it, not last year's total."""
    spd = 8
    kw, extra = _case(spd)
    nt = int(kw['atm']['tair'].shape[0])
    ydays = [d.timetuple().tm_yday for d in kw['batch'].dates]
    last = max(i for i, y in enumerate(ydays) if y == 1)
    out = basin.simulate(**kw, full_energy=True, return_state=True, **extra)
    got = out['state']['carbon']['annual_npp_prev']
    dt = 86400.0 / spd
    c22 = torch.clamp(injected_npp[last - 1], min=0.0) \
        * _carbon.CONST_MWC / 1000.0 * dt
    year = sum(torch.clamp(n, min=0.0) for n in injected_npp[:last - 7]) \
        * _carbon.CONST_MWC / 1000.0 * dt
    assert nt > last + 1
    assert torch.allclose(got, c22, rtol=1e-12, atol=0.0)
    assert not torch.allclose(got, year)


def test_the_state_at_the_end_of_31_december_is_not_yet_turned_over(
        injected_npp):
    """vic_store writes the state after the last step of 31 December and the
    roll happens at the top of the first step of 1 January, so VIC's file
    still holds the old pair: the running total of the year just ended and
    the seed's year before."""
    spd = 8
    kw, extra = _case(spd)
    ydays = [d.timetuple().tm_yday for d in kw['batch'].dates]
    first = ydays.index(1)
    out = basin.simulate(**tsc.model_state.time_window(kw, 0, first),
                         full_energy=True, return_state=True, **extra)
    c = out['state']['carbon']
    dt = 86400.0 / spd
    total = sum(torch.clamp(n, min=0.0) for n in injected_npp[:first]) \
        * _carbon.CONST_MWC / 1000.0 * dt
    assert float(total.sum()) > 0.0
    assert torch.allclose(c['annual_npp'], total, rtol=1e-12, atol=0.0)
    assert torch.allclose(c['annual_npp_prev'],
                          torch.full_like(c['annual_npp_prev'], SEED_PREV))


@pytest.mark.parametrize('cuts', [[16], [19], [16, 19, 22]])
def test_a_run_cut_on_or_inside_1_january_is_the_single_run(cuts,
                                                            injected_npp):
    """The roll belongs to the step, not to the boundary between two runs:
    a second run that starts on the third step of 1 January rolls again."""
    kw, extra = _case(8)
    tsc._split_equals_single(kw, cuts, full_energy=True, **extra)


def test_a_run_started_on_1_january_rolls_the_seeded_running_total(
        injected_npp):
    """A state file read at the start of 1 January holds AnnualNPP and
    AnnualNPPPrev; the first step rolls the first into the second, so the
    seeded last year's production is replaced and the seeded running total
    is what the first step's litterfall is fed by."""
    spd = 8
    total = 240.0
    kw, extra = _case(spd, days=2, start=dtm.datetime(2008, 1, 1))
    extra['carbon_options'] = dict(extra['carbon_options'],
                                   annual_npp=total)
    out = basin.simulate(**kw, full_energy=True, **extra)
    dt = 86400.0 / spd
    ydays = [d.timetuple().tm_yday for d in kw['batch'].dates]
    cv = kw['mosaic'].cv
    prev, _, _ = _vic_prev(injected_npp, ydays,
                           torch.full_like(cv, SEED_PREV), dt,
                           annual0=torch.full_like(cv, total))
    assert torch.allclose(prev[0], torch.full_like(cv, total))
    want = (prev / (_carbon.CONST_DDAYS_PER_YEAR * _carbon.SEC_PER_DAY / dt)
            * cv).sum(-1).reshape(-1)
    got = out['carbon_Litterfall'].reshape(-1)
    assert torch.allclose(got, want, rtol=1e-12, atol=0.0)
    # and the seeded last year's production played no part after step 0
    lone = SEED_PREV / (_carbon.CONST_DDAYS_PER_YEAR * _carbon.SEC_PER_DAY
                        / dt)
    assert not torch.isclose(got, torch.tensor(lone).to(got)).any()
