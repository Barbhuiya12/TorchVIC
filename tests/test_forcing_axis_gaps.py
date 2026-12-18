"""A forcing time axis with a hole is refused, not re-dated.

A daily forcing is expanded to the model's step from its first record
(torchvic.forcing.daily.expand_forcing): the sub-daily stamps are written from
`stamps[0]`, the day of year MTCLIM computes each record's solar geometry for
is `start + i`, and its trailing 30- and 90-day windows run over consecutive
records. A day missing from the file, or a whole year's file missing from a
per-year archive, therefore moved every later record that many days earlier,
with the radiation of the wrong day, and nothing said so. A sub-daily forcing
with a hole was refused only by accident, with a message about records a day.
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from torchvic.forcing import daily as df                 # noqa: E402

DT = torch.float64
DAY = np.timedelta64(86400, 's')


def _daily(n=45, ncell=2, seed=3):
    """What the readers hand expand_forcing: {name: [time, cell]} and stamps."""
    g = torch.Generator().manual_seed(seed)
    i = torch.arange(n, dtype=DT)
    base = (8.0 - 14.0 * torch.cos(2.0 * torch.pi * i / 365.0)
            ).unsqueeze(1).expand(n, ncell)
    fields = dict(tmax=base + 6.0, tmin=base - 6.0,
                  prcp=10.0 * torch.rand(n, ncell, generator=g, dtype=DT))
    stamps = (np.datetime64('1985-06-01T00:00:00', 'ns')
              + np.arange(n) * DAY).astype('datetime64[ns]')
    return fields, stamps


def _expand(fields, stamps):
    return df.expand_forcing(fields, stamps, 24, [45.0, 46.0], [-120.0, -120.2],
                             [500.0, 900.0], time_zone_lng=-120.0,
                             log=lambda m: None)


def _take(fields, stamps, keep):
    keep = np.asarray(keep)
    return ({k: v[torch.as_tensor(keep)] for k, v in fields.items()},
            stamps[keep])


def test_a_gap_free_daily_axis_is_expanded_from_its_own_dates():
    fields, stamps = _daily()
    sub, st = _expand(fields, stamps)
    assert len(st) == len(stamps) * 24
    assert st[0] == stamps[0] and st[-1] == stamps[-1] + 23 * np.timedelta64(
        3600, 's')


def test_sub_second_noise_on_a_daily_axis_is_not_a_gap():
    """Stamps decoded from floating-point days carry fractions of a second."""
    fields, stamps = _daily()
    rng = np.random.default_rng(0)
    noisy = stamps + rng.integers(-400, 401, stamps.size).astype(
        'timedelta64[ms]')
    sub, st = _expand(fields, noisy)
    assert len(st) == len(stamps) * 24


def test_missing_days_are_refused_and_named():
    """The reported case: three days removed from a daily file."""
    fields, stamps = _daily()
    keep = np.r_[0:19, 22:len(stamps)]
    f, s = _take(fields, stamps, keep)
    with pytest.raises(ValueError) as e:
        _expand(f, s)
    msg = str(e.value)
    assert 'record 18 (%s' % str(stamps[18])[:10] in msg, msg
    assert str(stamps[22])[:10] in msg, msg
    assert '3 records missing' in msg, msg


def test_a_missing_year_file_is_refused():
    """Two per-year daily files with the year between them absent."""
    fields, a = _daily(30)
    _, b = _daily(30)
    b = b + 365 * DAY
    stamps = np.concatenate([a, b])
    f = {k: torch.cat([v, v]) for k, v in fields.items()}
    lost = int((b[0] - a[-1]) // DAY) - 1
    with pytest.raises(ValueError, match='%d records missing' % lost):
        _expand(f, stamps)


def test_out_of_order_and_repeated_records_are_refused():
    fields, stamps = _daily()
    order = np.arange(len(stamps))
    order[[10, 11]] = order[[11, 10]]
    f, s = _take(fields, stamps, order)
    with pytest.raises(ValueError, match='not later'):
        _expand(f, s)
    rep = np.r_[0:10, 9, 10:len(stamps)]
    f, s = _take(fields, stamps, rep)
    with pytest.raises(ValueError, match='not later'):
        _expand(f, s)


def test_axis_break_uses_the_commonest_step_and_names_the_first_break():
    from torchvic.io.forcing import axis_break
    t = (np.datetime64('2008-01-01T00:00:00')
         + np.arange(100) * np.timedelta64(3, 'h'))
    assert axis_break(t) is None
    assert axis_break(t[:1]) is None
    hole = np.r_[0:20, 28:100]
    msg = axis_break(t[hole])
    assert msg.startswith('record 19 (%s' % str(t[19]).replace('T', ' ')), msg
    assert '%d records missing' % (28 - 20) in msg and '3 h' in msg, msg
    two = np.r_[0:20, 28:60, 70:100]
    assert '1 more interval differs' in axis_break(t[two])


# ---------------------------------------------------------------------------
# Through the case loader, on VIC's Stehekin sample
# ---------------------------------------------------------------------------
STEHE_FORCING = os.path.join(_paths.SAMPLES, 'image', 'Stehekin', 'forcings',
                             'Stehekin_image_test.forcings_10days.1949.nc')


@pytest.fixture
def stehekin(monkeypatch):
    monkeypatch.setenv('test_data_dir', _paths.SAMPLES)
    if not os.path.exists(STEHE_FORCING) or not os.path.exists(
            _paths.STEHE_IMAGE_GLOBAL):
        pytest.skip("VIC's Stehekin sample is not present")


def _global(work, prefix, set_options, daily):
    """The Stehekin image global file with its forcing moved to
    `work/prefix`; a daily forcing declares TMAX, TMIN and PREC."""
    g = _paths.relocated_global(_paths.STEHE_IMAGE_GLOBAL,
                                set_options=dict(SNOW_BAND='FALSE',
                                                 **set_options))
    out = []
    for ln in open(g, encoding='utf-8').read().splitlines():
        w = ln.split()
        key = w[0] if w else ''
        if key == 'FORCING1':
            ln = 'FORCING1 %s/%s.' % (work, prefix)
        elif daily and key == 'FORCE_TYPE':
            if w[1] in ('AIR_TEMP', 'PRESSURE', 'SWDOWN', 'LWDOWN', 'VP',
                        'WIND'):
                continue
            if w[1] == 'PREC':
                ln = ('FORCE_TYPE PREC prcp\nFORCE_TYPE TMAX tmax\n'
                      'FORCE_TYPE TMIN tmin')
        out.append(ln)
    p = os.path.join(str(work), prefix + '.global')
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')
    return p


def _daily_file(ndays=60, start='1949-01-01'):
    """Stehekin's hourly forcing as daily records, repeated to `ndays`."""
    import xarray as xr
    h = xr.open_dataset(STEHE_FORCING).load()
    d = xr.Dataset(dict(tmax=h.tas.resample(time='1D').max(),
                        tmin=h.tas.resample(time='1D').min(),
                        prcp=h.prcp.resample(time='1D').sum()))
    d = xr.concat([d] * (ndays // d.sizes['time'] + 1), dim='time')
    d = d.isel(time=slice(0, ndays))
    d['time'] = np.datetime64(start) + np.arange(ndays) * DAY
    d['mask'] = h['mask']
    for v in ('tmax', 'tmin'):
        d[v].attrs['units'] = 'C'
    d['prcp'].attrs['units'] = 'mm'
    return d


@pytest.mark.reference
def test_case_load_refuses_a_daily_forcing_with_a_hole(stehekin, tmp_path):
    from torchvic import case
    d = _daily_file()
    d.to_netcdf(tmp_path / 'full.1949.nc')
    d.isel(time=np.r_[0:19, 22:60]).to_netcdf(tmp_path / 'gap.1949.nc')
    opt = dict(ENDMONTH='3', ENDDAY='1')
    full = case.load(_global(tmp_path, 'full', opt, True), device='cpu',
                     log=lambda *a: None)
    assert full.n_steps == 60 * 24
    with pytest.raises(ValueError, match='3 records missing') as e:
        case.load(_global(tmp_path, 'gap', opt, True), device='cpu',
                  log=lambda *a: None)
    assert '1949-01-19' in str(e.value) and '1949-01-23' in str(e.value)


@pytest.mark.reference
def test_case_load_refuses_a_missing_year_file(stehekin, tmp_path):
    from torchvic import case
    d = _daily_file(30)
    d.to_netcdf(tmp_path / 'my.1949.nc')
    d2 = d.copy()
    d2['time'] = np.datetime64('1951-01-01') + np.arange(30) * DAY
    d2.to_netcdf(tmp_path / 'my.1951.nc')
    g = _global(tmp_path, 'my', dict(ENDYEAR='1951', ENDMONTH='1',
                                     ENDDAY='30'), True)
    with pytest.raises(ValueError, match='records missing') as e:
        case.load(g, device='cpu', log=lambda *a: None)
    assert '1949-01-30' in str(e.value) and '1951-01-01' in str(e.value)


@pytest.mark.reference
def test_case_load_names_the_hole_in_an_hourly_forcing(stehekin, tmp_path):
    """Refused before as '24 steps a day with 1 record a day'."""
    import xarray as xr
    from torchvic import case
    h = xr.open_dataset(STEHE_FORCING).load()
    keep = np.ones(h.sizes['time'], bool)
    keep[100:148] = False
    h.isel(time=np.nonzero(keep)[0]).to_netcdf(tmp_path / 'gap.1949.nc')
    with pytest.raises(ValueError) as e:
        case.load(_global(tmp_path, 'gap', {}, False), device='cpu',
                  log=lambda *a: None)
    msg = str(e.value)
    assert '48 records missing' in msg, msg
    assert 'with a forcing of 1 records a day' not in msg, msg
