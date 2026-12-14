"""The MELTING season flag at the two boundary days of the year.

solve_snow.c:359-366 sets MELTING on an isothermal pack (coldcontent >= 0)
only inside the hemisphere's season: north is `day_in_year > 60 &&
day_in_year < 273`, south is `day_in_year < 60 || day_in_year > 273`.
Days 60 and 273 are in neither season, so a pack that first turns
isothermal on one of them keeps MELTING false in both hemispheres. The
southern season is therefore not the complement of the northern one.

The forcing makes a thin pack (two snow days at 0.4 C, then 2 C and dry)
whose cold content first reaches zero on the 19th day, so the flag of
that day is decided by that day's season alone. The same run is made
with the date moved to either side of each boundary, on the eager step
and on the graph path (the step the CUDA graphs capture, run on a CPU by
the module's check mode); a captured replay is the `gpu` test.
"""
import datetime as dtm

import pytest
import torch

from torchvic.core import column, vegetation
from torchvic.model import basin

torch.set_default_dtype(torch.float64)

ND = 19                     # the pack is first isothermal on the last day
LAT = (45.0, -45.0)         # north cell, south cell


def _vic_season(doy, lat):
    """solve_snow.c:361-364 written as the C does."""
    return ((lat >= 0 and (doy > 60 and doy < 273))
            or (lat < 0 and (doy < 60 or doy > 273)))


# (date of the last step, its day_in_year in 2003, a non-leap year)
DAYS = [(dtm.datetime(2003, 2, 28), 59), (dtm.datetime(2003, 3, 1), 60),
        (dtm.datetime(2003, 3, 2), 61), (dtm.datetime(2003, 9, 29), 272),
        (dtm.datetime(2003, 9, 30), 273), (dtm.datetime(2003, 10, 1), 274)]


def _mosaic(n, kw, device):
    return vegetation.VegMosaic(
        cv=torch.tensor([[0.6, 0.4]] * n, **kw),
        lai=torch.full((n, 2, 12), 2.0, **kw),
        albedo=torch.full((n, 2, 12), 0.15, **kw),
        veg_rough=torch.full((n, 2, 12), 0.1, **kw),
        displacement=torch.full((n, 2, 12), 0.6, **kw),
        rmin=torch.full((n, 2), 100.0, **kw),
        rgl=torch.full((n, 2), 100.0, **kw),
        rarc=torch.full((n, 2), 50.0, **kw),
        root_frac=torch.tensor([0.3, 0.3, 0.4], **kw).view(1, 1, 3)
        .expand(n, 2, 3).clone(),
        dtype=torch.float64, device=device,
        wind_h=torch.full((n, 2), 10.0, **kw),
        rad_atten=torch.full((n, 2), 0.5, **kw),
        wind_atten=torch.full((n, 2), 0.5, **kw),
        trunk_ratio=torch.full((n, 2), 0.2, **kw),
        overstory=torch.zeros(n, 2, **kw))


def _soil(n, kw):
    one = torch.ones(n, **kw)
    sp = column.SoilParams(
        b_infilt=0.2 * one, Ds=0.02 * one, Dsmax=10 * one, Ws=0.8 * one,
        c=2 * one, expt=torch.stack([4 * one] * 3, -1),
        Ksat=torch.stack([250 * one] * 3, -1),
        max_moist=torch.stack([100 * one, 300 * one, 600 * one], -1),
        resid_moist=torch.stack([10 * one] * 3, -1),
        runoff_steps_per_day=24, model_steps_per_day=1)
    sp.thermal = dict(
        avg_temp=4 * one, dp=4 * one,
        depth=torch.tensor([[0.1, 0.3, 1.0]], **kw).expand(n, 3).clone(),
        bulk_density=torch.full((n, 3), 1500.0, **kw),
        soil_density=torch.full((n, 3), 2650.0, **kw),
        quartz=torch.full((n, 3), 0.4, **kw), rough=0.01 * one,
        snow_rough=0.001 * one)
    return sp


def _params(kw):
    return {k: torch.tensor(v, **kw) for k, v in dict(
        pcf=1., t_max_snow=.5, t_min_rain=-.5, rs=120., et_beta=1.,
        new_snow_albedo=.85, alb_accum_a=.94, alb_accum_b=.58,
        alb_thaw_a=.82, alb_thaw_b=.46, uh_shape=2.5, uh_scale=2.,
        lai_scale=1., rmin_scale=1., w_crit=.7, w_wilt=.3).items()}


class _Batch(object):
    def __init__(self, last, nd, device, kw):
        n = len(LAT)
        self.dates = [last - dtm.timedelta(days=nd - 1 - i)
                      for i in range(nd)]
        self.latitude = torch.tensor(LAT, **kw)
        self.elevation = torch.full((n,), 1000.0, **kw)
        self.cell_area = torch.full((n,), 1.0e6, **kw)
        self.source2outlet = torch.zeros(n, dtype=torch.long, device=device)
        self.n_outlets = 1


def _run(last, nd=ND, device='cpu'):
    """Final state of a run of `nd` days ending on `last`: MELTING per
    cell (the cell's two tiles agree) and the pack's cold content."""
    device = torch.device(device)
    kw = dict(dtype=torch.float64, device=device)
    n = len(LAT)
    snow_days = 2
    tair = torch.tensor([0.4] * snow_days + [2.0] * (nd - snow_days), **kw)
    prcp = torch.tensor([10.0] * snow_days + [0.0] * (nd - snow_days), **kw)
    tair = tair.view(nd, 1).expand(nd, n).clone()
    prcp = prcp.view(nd, 1).expand(nd, n).clone()
    ones = torch.ones(nd, n, **kw)
    atm = dict(tair=tair, tmax=tair + 2.0, tmin=tair - 2.0, prcp=prcp,
               press=95000.0 * ones, vp=300.0 * ones, eact_air=300.0 * ones,
               vpd=200.0 * ones, shortwave=150.0 * ones,
               longwave=260.0 * ones, wind=2.0 * ones,
               air_dens=1.25 * ones, lv=2.5e6 * ones)
    with torch.no_grad():
        out = basin.simulate(
            _Batch(last, nd, device, kw), atm, _params(kw), _soil(n, kw),
            mosaic=_mosaic(n, kw, device), steps_per_day=1,
            full_energy=False, return_state=True)
    st = out['state']
    # [cell, tile] on the padded grid, one row per covered tile (cell
    # major) on the graph path: a row per cell either way
    melting = st['melting'].reshape(n, -1)
    cold = st['snow']['cold_content'].reshape(n, -1)
    assert (melting == melting[:, :1]).all()
    assert (cold == cold[:, :1]).all()
    return [bool(m) for m in melting[:, 0]], [float(c) for c in cold[:, 0]]


def _expected(doy):
    return [bool(_vic_season(doy, lat)) for lat in LAT]


def test_season_flags_follow_solve_snow_c():
    for doy in range(1, 367):
        north, south = basin._snow_season(doy)
        assert north == _vic_season(doy, 45.0), doy
        assert south == _vic_season(doy, -45.0), doy
    # the two boundary days belong to neither hemisphere
    for doy in (60, 273):
        assert basin._snow_season(doy) == (False, False)


@pytest.mark.parametrize('last,doy', DAYS)
def test_melting_flag_on_the_step_the_pack_turns_isothermal(last, doy):
    # the premise: one day earlier the pack is still below 0 C, on the
    # day it is isothermal, so the day's season is the whole decision
    before_melting, before_cc = _run(last - dtm.timedelta(days=1), ND - 1)
    assert not any(before_melting) and all(c < 0.0 for c in before_cc)
    melting, cc = _run(last)
    assert all(c >= 0.0 for c in cc), cc
    assert melting == _expected(doy), (doy, melting)


@pytest.mark.parametrize('last,doy', DAYS)
def test_melting_flag_on_the_graph_path(last, doy, monkeypatch):
    """The graph's step reads the season from a device buffer; run on a
    CPU by the check mode that runs the graph-safe step in place of a
    capture."""
    monkeypatch.setattr(basin, 'SYNC_CHECK', True)
    basin.GRAPH_STATS.clear()
    melting, cc = _run(last)
    assert basin.GRAPH_STATS.get('steps') == ND, basin.GRAPH_STATS
    assert all(c >= 0.0 for c in cc), cc
    assert melting == _expected(doy), (doy, melting)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('last,doy', DAYS)
def test_melting_flag_in_a_captured_graph(last, doy):
    """The same on a CUDA device, with the step captured and replayed."""
    basin.GRAPH_STATS.clear()
    melting, cc = _run(last, device='cuda')
    assert basin.GRAPH_STATS.get('graphs', 0) >= 1, basin.GRAPH_STATS
    assert all(c >= 0.0 for c in cc), cc
    assert melting == _expected(doy), (doy, melting)
