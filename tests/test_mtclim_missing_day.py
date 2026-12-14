"""A missing day in a daily forcing record stays a missing day.

`mtclim.trailing_mean` (30 days of temperature range, 90 of precipitation)
used a running sum, so one NaN made every later day NaN; and the dewpoint
iteration took its stopping rms over all days of the cell, so one NaN day
made `NaN > tol` False and stopped the cell after one pass. A gap on day k
must give a gap on day k, a window mean over the days that are there for the
days that reach it, and the clean answer elsewhere.
"""
import datetime

import numpy as np
import pytest
import torch

from torchvic.forcing import daily, mtclim

DT = torch.float64
#: other test modules set a default device at import; take the live one
DEV = torch.empty(0).device

N = 400
GAP = 150


def _record(seed=1, lat=30.0):
    rng = np.random.default_rng(seed)
    i = np.arange(N)
    base = 11.0 - 14.0 * np.cos(2 * np.pi * (i + 10) / 365.0)
    tmax = base + 4 + 6 * rng.random(N)
    tmin = base - 4 - 6 * rng.random(N)
    prcp = (rng.random(N) < 0.3) * 25.0 * rng.random(N)
    return {'tmax': tmax, 'tmin': tmin, 'prcp': prcp}


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=DT, device=DEV)


def _run(rec, lat=30.0, elev=500.0, obs=None):
    """`obs` maps 'shortwave' and/or 'vp' to an observed daily [N] series."""
    obs = obs or {}
    yday = [j % 365 + 1 for j in range(N)]
    return mtclim.disaggregate(
        yday, _t(rec['prcp'])[None], _t(rec['tmax'])[None],
        _t(rec['tmin'])[None], _t([lat]), _t([elev]),
        srad_in=obs['shortwave'][None] if 'shortwave' in obs else None,
        vp_in=obs['vp'][None] if 'vp' in obs else None, device=DEV)


def _observed(which):
    """Observed daily shortwave (24-hour mean, W/m2) and/or vapour pressure
    (Pa) for `which`: the clean record's own estimates restated in the
    units a caller passes, so they are plausible values of the right size,
    finite on every day."""
    clean = _run(_record())
    out = {}
    if 'shortwave' in which:
        out['shortwave'] = (clean['s_srad'][0] * clean['s_dayl'][0]
                            / mtclim.SEC_PER_DAY)
    if 'vp' in which:
        out['vp'] = clean['s_vp'][0].clone()
    return out


def _gap(rec, var, day):
    out = {k: v.copy() for k, v in rec.items()}
    out[var][day] = np.nan
    return out


def _old_trailing_mean(x, w):
    """The running-sum form the module used before."""
    n = x.shape[-1]
    zero = torch.zeros_like(x[..., :1])
    cs = torch.cat([zero, torch.cumsum(x, -1)], -1)
    i = torch.arange(1, n + 1, device=x.device)
    lo = torch.clamp(i - w, min=0)
    cnt = (i - lo).to(x.dtype)
    return (cs[..., 1:] - torch.index_select(cs, -1, lo)) / cnt


@pytest.mark.parametrize('w', [30, 90])
def test_trailing_mean_takes_the_days_that_are_there(w):
    rng = np.random.default_rng(3)
    x = rng.random((2, 200))
    x[0, 50] = np.nan
    x[1, 3] = np.nan
    got = mtclim.trailing_mean(_t(x), w).cpu().numpy()
    want = np.empty_like(x)
    for c in range(2):
        for d in range(200):
            win = x[c, max(0, d - w + 1):d + 1]
            want[c, d] = np.nanmean(win)
    assert np.isfinite(got).all()
    assert np.allclose(got, want, rtol=0, atol=1e-13)


def test_trailing_mean_of_a_window_with_no_day_is_missing():
    x = torch.ones(1, 60, dtype=DT, device=DEV)
    x[0, 10:25] = float('nan')
    got = mtclim.trailing_mean(x, 10)[0]
    # days 19..24 have only gap days in the 10-day window
    assert torch.isnan(got[19:25]).all()
    assert torch.isfinite(got[:19]).all() and torch.isfinite(got[25:]).all()


@pytest.mark.parametrize('w', [30, 90])
def test_trailing_mean_without_a_gap_is_unchanged_to_the_bit(w):
    x = _t(np.random.default_rng(5).normal(size=(3, 300)) * 10.0)
    assert torch.equal(mtclim.trailing_mean(x, w), _old_trailing_mean(x, w))


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
@pytest.mark.parametrize('day', [GAP, N - 1])
def test_one_missing_day_is_missing_on_that_day_only(var, day):
    rec = _record()
    clean = _run(rec)
    gap = _run(_gap(rec, var, day))
    for key in ('s_srad', 's_vp'):
        bad = torch.isnan(gap[key][0]).nonzero().flatten().tolist()
        assert bad == [day], (key, bad[:5], len(bad))
        # the days before the gap are the clean run's, bit for bit: the
        # dewpoint iteration of the cell did not stop early
        assert torch.equal(gap[key][0, :day], clean[key][0, :day]), key
        # and so are the days no window reaches any more, to the round-off
        # of the running sums (about 1e-13 on 500 W/m2)
        far = slice(day + 91, N)
        assert torch.allclose(gap[key][0, far], clean[key][0, far],
                              rtol=0, atol=1e-9), key


def test_a_gap_in_one_cell_leaves_its_neighbour_alone():
    rec = _record()
    other = _record(seed=2)
    both = {k: np.stack([rec[k], other[k]]) for k in rec}
    both['tmax'][0, GAP] = np.nan
    yday = [j % 365 + 1 for j in range(N)]
    lat, elev = _t([30.0, 30.0]), _t([500.0, 500.0])
    got = mtclim.disaggregate(yday, _t(both['prcp']), _t(both['tmax']),
                              _t(both['tmin']), lat, elev, device=DEV)
    ref = mtclim.disaggregate(yday, _t(other['prcp'])[None],
                              _t(other['tmax'])[None],
                              _t(other['tmin'])[None], lat[:1], elev[:1],
                              device=DEV)
    for key in ('s_srad', 's_vp'):
        assert torch.equal(got[key][1:2], ref[key]), key


def test_the_stopping_rms_leaves_out_missing_days_and_keeps_the_plain_mean():
    a = _t(np.random.default_rng(7).normal(size=(2, 50)))
    b = a + 0.1
    assert torch.equal(mtclim._rms_change(b, a),
                       torch.sqrt(((b - a) ** 2).mean(-1)))
    b2 = b.clone()
    b2[0, 3] = float('nan')
    got = mtclim._rms_change(b2, a)
    assert torch.isfinite(got).all()
    assert torch.allclose(got, torch.full_like(got, 0.1), rtol=1e-12)
    b2[0] = float('nan')
    got = mtclim._rms_change(b2, a)
    assert torch.isnan(got[0]) and torch.isfinite(got[1])


#: the window, in days, of the mean that reads each variable: the 30-day
#: temperature range for a gap in tmax or tmin, the 90-day precipitation
WINDOW = {'tmax': 30, 'tmin': 30, 'prcp': 90}


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
def test_the_days_the_window_reaches_use_the_days_present(var):
    # the w-1 days after the gap have a window with the gap in it: they are
    # finite, they take the mean of the days present and so they differ from
    # the record without the gap; the days beyond them are the clean run's
    rec = _record()
    clean = _run(rec)
    gap = _run(_gap(rec, var, GAP))
    w = WINDOW[var]
    reach = list(range(GAP + 1, GAP + w))
    for key in ('s_srad', 's_vp'):
        d = (gap[key][0] - clean[key][0]).abs()
        assert torch.isfinite(d[GAP + 1:]).all(), key
        differ = (d[GAP + 1:] > 1e-9).nonzero().flatten() + GAP + 1
        assert differ.tolist() == reach, (key, differ[:3].tolist(),
                                          len(differ))
        assert float(d[GAP + w:].max()) < 1e-9, key


def _hourly(rec, obs=None):
    days = {k: _t(v)[None] for k, v in rec.items()}
    days.update({k: v[None] for k, v in (obs or {}).items()})
    return daily.daily_to_subdaily(days, datetime.date(2001, 1, 1), 30.0,
                                   80.0, 500.0, steps_per_day=24, device=DEV)


def _nan_hours(x):
    return torch.isnan(x[0]).nonzero().flatten().tolist()


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
def test_what_a_missing_day_makes_missing_in_the_hourly_forcing(var):
    """Which hours are NaN, for each variable the gap can be in (a record
    that starts at hour 0 of day 0, one step per hour, no time-zone shift,
    so hour h is hour h % 24 of day h // 24)."""
    rec = _record()
    out = _hourly(_gap(rec, var, GAP))
    day = slice(GAP * 24, (GAP + 1) * 24)

    # shortwave and cloud fraction: the gap day only, whichever variable
    for key in ('shortwave', 'tskc'):
        assert _nan_hours(out[key]) == list(range(day.start, day.stop)), key

    # precipitation: the gap day only, and only for a gap in prcp
    want = list(range(day.start, day.stop)) if var == 'prcp' else []
    assert _nan_hours(out['prcp']) == want

    # vapour pressure and longwave: 48 contiguous hours around the gap
    # day's own value, inside days GAP-1 .. GAP+1
    for key in ('vp', 'vpd', 'longwave'):
        h = _nan_hours(out[key])
        assert len(h) == 48, (key, len(h))
        assert h == list(range(h[0], h[0] + 48)), key
        assert (GAP - 1) * 24 <= h[0] and h[-1] < (GAP + 2) * 24, key
        assert h[0] < day.start and h[-1] >= day.stop - 1, key

    # air temperature and pressure: only for a gap in tmax or tmin, 24
    # contiguous hours, reaching into the next day for tmax and into the
    # previous day for tmin
    for key in ('tair', 'press'):
        h = _nan_hours(out[key])
        if var == 'prcp':
            assert h == [], key
            continue
        assert len(h) == 24 and h == list(range(h[0], h[0] + 24)), key
        if var == 'tmax':
            assert day.start <= h[0] < day.stop, key
            assert (GAP + 1) * 24 <= h[-1] < (GAP + 2) * 24, key
        else:
            assert (GAP - 1) * 24 <= h[0] < day.start, key
            assert day.start <= h[-1] < day.stop, key

    # wind is not forced by any of the three
    assert _nan_hours(out['wind']) == []


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
def test_the_hourly_forcing_outside_the_gap_and_its_windows_is_the_clean_one(
        var):
    rec = _record()
    clean = _hourly(rec)
    out = _hourly(_gap(rec, var, GAP))
    w = WINDOW[var]
    for key in ('tair', 'press', 'shortwave', 'longwave', 'vp', 'prcp',
                'wind'):
        a, b = out[key][0], clean[key][0]
        bad = torch.isnan(a)
        first = int(bad.nonzero()[0]) if bool(bad.any()) else a.numel()
        # before the first missing hour: the clean run, bit for bit
        assert torch.equal(a[:first], b[:first]), key
        # beyond the window of the mean, to round-off
        far = (GAP + w + 1) * 24
        assert torch.allclose(a[far:], b[far:], rtol=0, atol=1e-9), key
    # air temperature and pressure read no window: the clean run wherever
    # they are not missing, to the end of the record
    for key in ('tair', 'press'):
        ok = ~torch.isnan(out[key][0])
        assert torch.equal(out[key][0][ok], clean[key][0][ok]), key


#: which of the two observations the caller passes (`docs/guide/inputs.md`
#: tells users to pass both when they have them)
OBSERVED = {'both': ('shortwave', 'vp'), 'shortwave': ('shortwave',),
            'vp': ('vp',)}


def _daily_expect(which, var):
    """For each daily MTCLIM output, (days that are NaN, days that differ
    from the record without the gap by more than 1e-9) when `which` are
    observed and the gap is in `var`."""
    none = ([], [])
    reach = list(range(GAP + 1, GAP + WINDOW[var]))
    e = {'s_srad': none, 's_tskc': none, 's_vp': none}
    if which == 'both':
        # nothing is estimated, so nothing reads a window and nothing is lost
        return e
    if which == 'shortwave':
        if var == 'prcp':
            # the humidity estimate reads the 90-day precipitation mean, the
            # gap day's own value included, and the cloud fraction is
            # inferred from the shortwave and that vapour pressure
            e['s_tskc'] = e['s_vp'] = ([], [GAP] + reach)
        else:
            # the humidity estimate of the gap day is missing, and the cloud
            # fraction inferred from the shortwave and the vapour pressure
            e['s_tskc'] = e['s_vp'] = ([GAP], [])
        return e
    # vapour pressure observed, radiation estimated
    e['s_srad'] = e['s_tskc'] = ([GAP], [] if var == 'prcp' else reach)
    return e


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
@pytest.mark.parametrize('which', list(OBSERVED))
def test_an_observed_value_keeps_its_gap_day_in_the_daily_estimate(which,
                                                                    var):
    rec = _record()
    obs = _observed(OBSERVED[which])
    clean = _run(rec, obs=obs)
    gap = _run(_gap(rec, var, GAP), obs=obs)
    want = _daily_expect(which, var)
    for key in ('s_srad', 's_tskc', 's_vp'):
        nan = torch.isnan(gap[key][0]).nonzero().flatten().tolist()
        d = (gap[key][0] - clean[key][0]).abs()
        differ = ((d > 1e-9) & torch.isfinite(d)).nonzero().flatten().tolist()
        assert (nan, differ) == want[key], (key, nan[:3], differ[:3])
    # an observed series is the one that comes out, on the gap day too (the
    # observations are the clean estimates, so they are the same numbers)
    est = _run(rec)
    for name, key in (('shortwave', 's_srad'), ('vp', 's_vp')):
        if name in obs:
            assert torch.allclose(gap[key][0], est[key][0], rtol=0, atol=1e-9)


#: NaN hours of longwave at 24 steps per day, measured: the steps where the
#: air temperature, `tskc` or vapour pressure is missing together
LONGWAVE_NAN_HOURS = {
    ('both', 'tmax'): 24, ('both', 'tmin'): 24, ('both', 'prcp'): 0,
    ('shortwave', 'tmax'): 48, ('shortwave', 'tmin'): 48,
    ('shortwave', 'prcp'): 0,
    ('vp', 'tmax'): 29, ('vp', 'tmin'): 34, ('vp', 'prcp'): 24,
}


@pytest.mark.parametrize('var', ['prcp', 'tmax', 'tmin'])
@pytest.mark.parametrize('which', list(OBSERVED))
def test_what_a_missing_day_makes_missing_with_observed_shortwave_or_vp(
        which, var):
    """The docstring of `daily_to_subdaily` for an observed `shortwave` or
    `vp`: it keeps its value on the gap day, so what rests on it differs
    from the estimated case."""
    rec = _record()
    gap = _gap(rec, var, GAP)
    est = _hourly(gap)                              # nothing observed
    out = _hourly(gap, _observed(OBSERVED[which]))
    obs = OBSERVED[which]
    day = list(range(GAP * 24, (GAP + 1) * 24))

    # air temperature, pressure and precipitation do not read the
    # observations: they are the estimated case's
    for key in ('tair', 'press', 'prcp'):
        assert _nan_hours(out[key]) == _nan_hours(est[key]), key
    assert _nan_hours(out['prcp']) == (day if var == 'prcp' else [])

    sw = [] if 'shortwave' in obs else day
    if 'vp' in obs or ('shortwave' in obs and var == 'prcp'):
        vp = []     # observed, or an estimate that has only the gap's rain
    else:
        vp = _nan_hours(est['vp'])
    if 'shortwave' not in obs:
        tskc = day
    elif 'vp' not in obs and var != 'prcp':
        tskc = day      # inferred from the estimated vapour pressure
    else:
        tskc = []
    assert _nan_hours(out['shortwave']) == sw
    assert _nan_hours(out['vp']) == vp
    assert _nan_hours(out['tskc']) == tskc
    lw = sorted(set(_nan_hours(out['tair'])) | set(tskc) | set(vp))
    assert _nan_hours(out['longwave']) == lw
    assert len(lw) == LONGWAVE_NAN_HOURS[(which, var)]

    # the hours before the gap's reach are the clean run's, bit for bit: the
    # hourly vapour pressure joins each day's value to the next day's, so
    # the day before the gap is the first that can see it
    clean = _hourly(rec, _observed(obs))
    before = (GAP - 1) * 24
    for key in ('tair', 'press', 'shortwave', 'longwave', 'vp', 'tskc'):
        assert torch.equal(out[key][0][:before], clean[key][0][:before]), key
