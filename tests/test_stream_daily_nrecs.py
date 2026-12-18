"""A streamed run (open_stream) of a DAILY forcing takes its window as
case.load does.

The window is the global file's STARTYEAR..STARTDAY to ENDYEAR/ENDMONTH/ENDDAY
or to NRECS model steps (get_global_param.c:686-768). NRECS counts steps of
MODEL_STEPS_PER_DAY a day, so 48 steps at 24 a day are two days. case.load
turns it into forcing records with the model's step; the stream read the
daily forcing's window with a step of 1 (NRECS read as days) and took the end
from ENDYEAR/ENDMONTH/ENDDAY, which a global file with NRECS does not have
(NaT): a small NRECS failed on a tensor-size mismatch while the forcing was
expanded and a larger one was refused as not covered by the forcing. The
stream also cut a daily window by the start date alone, so a STARTSEC left
the whole first day in; it now drops it, as case.load does.
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from torchvic import case as C                           # noqa: E402
from torchvic.coupling import vic_stream                 # noqa: E402

FORCING = os.path.join(_paths.SAMPLES, 'image', 'Stehekin', 'forcings',
                       'Stehekin_image_test.forcings_10days.1949.nc')
DAYS = 60
DT = torch.float64


@pytest.fixture(autouse=True)
def _stehe_env(monkeypatch):
    monkeypatch.setenv('test_data_dir', _paths.SAMPLES)


def _daily_forcing(path):
    """The Stehekin sample's ten hourly days as a daily file (tmax, tmin,
    prcp), repeated to DAYS days."""
    import xarray as xr
    h = xr.open_dataset(FORCING).load()
    d = xr.Dataset(dict(tmax=h.tas.resample(time='1D').max(),
                        tmin=h.tas.resample(time='1D').min(),
                        prcp=h.prcp.resample(time='1D').sum()))
    d = xr.concat([d] * (DAYS // d.sizes['time']), dim='time')
    d['time'] = np.datetime64('1949-01-01') + np.arange(DAYS) * np.timedelta64(
        1, 'D')
    d['mask'] = h['mask']
    for v in ('tmax', 'tmin'):
        d[v].attrs['units'] = 'C'
    d['prcp'].attrs['units'] = 'mm'
    d.to_netcdf(path)


def _global(tmp_path, window):
    """The Stehekin image global file on the daily forcing, with `window`
    lines (NRECS, or ENDYEAR/ENDMONTH/ENDDAY) in place of its own end."""
    if not os.path.exists(FORCING) or not os.path.exists(
            _paths.STEHE_IMAGE_GLOBAL):
        pytest.skip('VIC\'s Stehekin sample is not present')
    _daily_forcing(str(tmp_path / 'daily.1949.nc'))
    base = _paths.relocated_global(_paths.STEHE_IMAGE_GLOBAL,
                                   set_options={'SNOW_BAND': 'FALSE'})
    out = []
    for ln in open(base, encoding='utf-8').read().splitlines():
        k = ln.split()[0] if ln.split() else ''
        if k in ('ENDYEAR', 'ENDMONTH', 'ENDDAY', 'NRECS'):
            continue
        if k == 'FORCING1':
            ln = 'FORCING1 %s/daily.' % tmp_path
        if k == 'FORCE_TYPE' and ln.split()[1] in (
                'AIR_TEMP', 'PRESSURE', 'SWDOWN', 'LWDOWN', 'VP', 'WIND'):
            continue
        if k == 'FORCE_TYPE' and ln.split()[1] == 'PREC':
            ln = ('FORCE_TYPE PREC prcp\nFORCE_TYPE TMAX tmax\n'
                  'FORCE_TYPE TMIN tmin')
        out.append(ln)
    out += window
    p = str(tmp_path / 'daily.global')
    open(p, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    return p


def _stream(path):
    return vic_stream.open_stream(path, 'cpu', DT, stream=True,
                                  log=lambda *a: None)


def _same_window(path, n_days):
    case = C.load(path, device='cpu', dtype=DT, log=lambda *a: None)
    drv = _stream(path)
    assert drv is not None, 'the stream declined a case it can build'
    try:
        assert case.n_steps == n_days * 24
        assert len(drv.dates) == case.n_steps
        assert drv.dates[0] == case.dates[0]
        assert drv.dates[-1] == case.dates[-1]
        # the streamed forcing is the loaded case's, value for value
        for k in ('tair', 'prcp', 'press', 'shortwave', 'longwave', 'wind'):
            assert torch.equal(drv.host[k], case.atm[k].cpu()), k
    finally:
        drv.close()
    return case


def test_nrecs_counts_model_steps_of_a_daily_forcing(tmp_path):
    """NRECS 48 at 24 steps a day is two days: the stream's window is
    case.load's (the reported failure: a size mismatch of 1464 against
    1440)."""
    p = _global(tmp_path, ['NRECS 48'])
    case = _same_window(p, 2)
    assert str(case.dates[-1]) == '1949-01-02 23:00:00'


def test_nrecs_longer_than_the_forcing_read_as_days_is_not_refused(tmp_path):
    """NRECS 240 is ten days; read as days it overran the forcing and was
    refused as not covered."""
    p = _global(tmp_path, ['NRECS 240'])
    _same_window(p, 10)


def test_a_dated_end_is_the_same_window(tmp_path):
    """ENDYEAR/ENDMONTH/ENDDAY keep their window: the days the end date
    names, whole."""
    p = _global(tmp_path, ['ENDYEAR 1949', 'ENDMONTH 1', 'ENDDAY 4'])
    case = _same_window(p, 4)
    assert str(case.dates[-1]) == '1949-01-04 23:00:00'


def test_a_start_second_drops_the_part_elapsed_first_day(tmp_path):
    """STARTSEC 43200 starts the run at noon on 1949-01-01. window() takes
    the records of a daily forcing from the first one that starts at or
    after the start, so the first day is dropped: 1949-01-02 00:00 ..
    01-04 23:00, 72 steps, in case.load and in the stream. (The stream
    cut the daily window by the start date alone, without the seconds, and
    took the whole first day: 96 steps. A daily forcing with STARTSEC 0
    keeps its first day, see test_a_dated_end_is_the_same_window.)"""
    p = _global(tmp_path, ['STARTSEC 43200', 'ENDYEAR 1949', 'ENDMONTH 1',
                           'ENDDAY 4'])
    case = _same_window(p, 3)
    assert str(case.dates[0]) == '1949-01-02 00:00:00'
    assert str(case.dates[-1]) == '1949-01-04 23:00:00'


def test_a_start_second_with_nrecs_is_the_loaded_window(tmp_path):
    """NRECS 48 from noon on 1949-01-01: the stream's window is case.load's,
    1949-01-02 00:00 .. 01-03 23:00 (48 steps)."""
    p = _global(tmp_path, ['STARTSEC 43200', 'NRECS 48'])
    case = _same_window(p, 2)
    assert str(case.dates[0]) == '1949-01-02 00:00:00'
    assert str(case.dates[-1]) == '1949-01-03 23:00:00'
