"""A forcing on a NOLEAP or 360_day calendar loads and runs on its own dates.

The readers (`ImageForcing.step_seconds`, `local_days`, `axis_break`), the
calendar check (`case._forcing_calendar`) and the history writer all take the
cftime stamps a NetCDF time axis decodes to under such a calendar, but the
steps between them converted the stamps with `pandas.Timestamp` (every
sub-daily model step), `numpy.datetime64.astype` (every daily forcing) and
`datetime.date` (the daily bins), none of which holds a 30 February or counts
the day of year of a calendar without 29 February. A hourly Stehekin forcing
with `CALENDAR NOLEAP` stopped with "Cannot convert input ... DatetimeNoLeap
to Timestamp", and a daily one with "'DatetimeNoLeap' object has no attribute
'astype'".

The dates a run steps on are the file's own, as VIC's are in the global
file's calendar: the day of year (the snow melt season, the CARBON zenith
angle, the MTCLIM solar geometry) is the calendar's.
"""
import datetime
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from torchvic import case as tcase                       # noqa: E402
from torchvic.forcing import daily as df                 # noqa: E402
from torchvic.io.forcing import aggregate_to_daily       # noqa: E402

cftime = pytest.importorskip('cftime')
DT = torch.float64
NOLEAP, D360 = cftime.DatetimeNoLeap, cftime.Datetime360Day


def _axis(mk, start, n, **step):
    return np.array([mk(*start) + datetime.timedelta(**step) * i
                     for i in range(n)], dtype=object)


def _gp(**opts):
    class GP(object):
        path = 'global.txt'

        def get_int(self, k):
            v = opts.get(k)
            return None if v is None else int(v)
    return GP()


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------
def test_daily_bins_of_a_360_day_axis_are_dates_of_that_calendar():
    """30 February has no python date; the bins are the axis's own days."""
    t = _axis(D360, (1949, 2, 29), 24 * 3, hours=1)       # 29 Feb .. 1 Mar
    f = {'tair': torch.arange(len(t), dtype=DT).reshape(-1, 1),
         'prcp': torch.ones(len(t), 1, dtype=DT)}
    out, dates = aggregate_to_daily(f, t, utc_offset=0.0,
                                    log=lambda *a: None)
    assert [(d.month, d.day) for d in dates] == [(2, 29), (2, 30), (3, 1)]
    assert all(d.calendar == '360_day' for d in dates)
    assert out['prcp'][:, 0].tolist() == [24.0, 24.0, 24.0]
    # a Gregorian axis still gives python dates
    g = np.datetime64('1949-01-01T00:00:00', 'ns') + np.arange(48) * np.timedelta64(
        1, 'h')
    _, gd = aggregate_to_daily({'prcp': torch.ones(48, 1, dtype=DT)}, g,
                               utc_offset=0.0, log=lambda *a: None)
    assert gd == [datetime.date(1949, 1, 1), datetime.date(1949, 1, 2)]


def test_a_noleap_axis_across_a_gregorian_leap_february_is_regular():
    """numpy converts a NOLEAP stamp to a Gregorian date without complaint,
    and 28 February to 1 March of 1952 then measured 2 days: the axis was
    refused as missing a record, and a 24 h axis had no step at all."""
    from torchvic.io.forcing import ImageForcing, axis_break, local_days
    t = _axis(NOLEAP, (1952, 2, 27), 5, days=1)
    assert [(x.month, x.day) for x in t] == [(2, 27), (2, 28), (3, 1), (3, 2),
                                             (3, 3)]
    assert ImageForcing.step_seconds(t) == 86400.0
    assert axis_break(t, step=86400, tol=1) is None
    assert axis_break(t) is None
    h = _axis(NOLEAP, (1952, 2, 28), 48, hours=1)          # 28 Feb, 1 Mar
    assert ImageForcing.step_seconds(h) == 3600.0
    assert axis_break(h) is None
    # the local day, 7 h behind the stamp, is the calendar's: 1 March 03:00
    # is 28 February 20:00, where Gregorian arithmetic says 29 February
    days = local_days(_axis(NOLEAP, (1952, 3, 1, 3), 2, hours=1), -7.0)
    assert list(days) == ['1952-02-28', '1952-02-28']
    # a hole is still found on such an axis
    gap = np.r_[0:2, 3:5]
    assert 'record 1' in axis_break(t[gap], step=86400, tol=1)


def test_a_window_is_read_in_the_forcing_calendar():
    t = _axis(D360, (1949, 1, 1), 60, days=1)
    a, b = tcase.window(_gp(STARTYEAR=1949, STARTMONTH=2, STARTDAY=29,
                            ENDYEAR=1949, ENDMONTH=2, ENDDAY=30), t, 1)
    assert (a, b) == (58, 60)
    # a year of a 360_day calendar ends on 30 December: the day after is 1 Jan
    t = _axis(D360, (1949, 12, 29), 4, days=1)
    a, b = tcase.window(_gp(STARTYEAR=1949, STARTMONTH=12, STARTDAY=29,
                            ENDYEAR=1949, ENDMONTH=12, ENDDAY=30), t, 1)
    assert (a, b) == (0, 2)


def test_a_date_the_calendar_does_not_have_is_named():
    t = _axis(NOLEAP, (1952, 2, 27), 4, days=1)
    with pytest.raises(ValueError, match='1952-02-29 is not a date of the '
                                         'noleap calendar'):
        tcase.window(_gp(STARTYEAR=1952, STARTMONTH=2, STARTDAY=29,
                         ENDYEAR=1952, ENDMONTH=3, ENDDAY=1), t, 1)


def test_the_streamed_runs_days_are_days_of_the_axis_calendar():
    """vic_stream._axis_days counts the daily forcing's days on the axis's
    own calendar: numpy days are Gregorian and hold no 30 February."""
    from torchvic.coupling.vic_stream import _axis_days
    # NOLEAP across a Gregorian leap February
    t = _axis(NOLEAP, (1952, 2, 27), 6, days=1)
    day = _axis_days(t)
    assert [(d.month, d.day) for d in day] == [(2, 27), (2, 28), (3, 1),
                                               (3, 2), (3, 3), (3, 4)]
    assert all(isinstance(d, NOLEAP) for d in day)
    # 360_day through 30 February; the stamps keep their hour of day
    t = _axis(D360, (1949, 2, 28), 8, hours=12)
    day = _axis_days(t)
    assert [(d.month, d.day, d.hour) for d in day[:6]] == [
        (2, 28, 0), (2, 28, 0), (2, 29, 0), (2, 29, 0), (2, 30, 0),
        (2, 30, 0)]
    # a Gregorian axis keeps numpy days
    g = (np.datetime64('1949-01-01T00:00:00', 'ns')
         + np.arange(5) * np.timedelta64(1, 'D'))
    assert _axis_days(g).dtype == np.dtype('datetime64[D]')


def _daily_fields(n, ncell=1):
    i = torch.arange(n, dtype=DT)
    base = (8.0 - 14.0 * torch.cos(2.0 * torch.pi * i / 365.0)
            ).unsqueeze(1).expand(n, ncell)
    return dict(tmax=base + 6.0, tmin=base - 6.0,
                prcp=2.0 * torch.ones(n, ncell, dtype=DT))


def _expand(fields, stamps):
    return df.expand_forcing(fields, stamps, 24, [45.0], [-120.0], [500.0],
                             time_zone_lng=-120.0, log=lambda m: None)


def test_a_daily_noleap_forcing_is_expanded_on_its_own_dates():
    t = _axis(NOLEAP, (1949, 1, 1), 40, days=1)
    sub, st = _expand(_daily_fields(40), t)
    assert len(st) == 40 * 24
    assert st[0] == t[0] and st[-1] == t[-1] + datetime.timedelta(hours=23)
    assert all(x.calendar == 'noleap' for x in st[::97])
    # 1949 has the same days on both calendars: the same forcing, bit for bit
    g = (np.datetime64('1949-01-01T00:00:00', 'ns')
         + np.arange(40) * np.timedelta64(86400, 's'))
    subg, _ = _expand(_daily_fields(40), g)
    for k in subg:
        assert torch.equal(sub[k], subg[k]), k


def test_the_day_of_year_of_a_noleap_axis_has_no_29_february(monkeypatch):
    """1952 is a Gregorian leap year: counting 366 days from 1 January 1952
    puts 31 December on day 366, and the NOLEAP record 365 is 1 January 1953,
    day 1 of the calendar."""
    seen = {}
    real = df.daily_to_subdaily

    def spy(days, start, *a, **k):
        seen['start'] = start
        return real(days, start, *a, **k)
    monkeypatch.setattr(df, 'daily_to_subdaily', spy)
    t = _axis(NOLEAP, (1952, 1, 1), 370, days=1)
    _expand(_daily_fields(370), t)
    yd = df._ydays(seen['start'], 370)
    assert yd[:365] == list(range(1, 366))
    assert yd[365:] == [1, 2, 3, 4, 5]
    t = _axis(D360, (1952, 1, 1), 365, days=1)
    _expand(_daily_fields(365), t)
    yd = df._ydays(seen['start'], 365)
    assert yd[:360] == list(range(1, 361)) and yd[360:] == [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Through the case loader, on VIC's Stehekin sample
# ---------------------------------------------------------------------------
sys.path.insert(0, HERE)
import test_forcing_axis_gaps as _gaps                   # noqa: E402


@pytest.fixture
def stehekin(monkeypatch, tmp_path_factory):
    monkeypatch.setenv('test_data_dir', _paths.SAMPLES)
    # `_paths.relocated_global` writes its copy of VIC's global file to one
    # path that every test module of the process shares (test_coupling_vic
    # holds it from import): a test that sets CALENDAR or the end date there
    # would hand the next module a different file. Each test gets its own.
    here = str(tmp_path_factory.mktemp('relocated'))
    monkeypatch.setattr(_paths, '_tmpdir', lambda: here)
    if not os.path.exists(_gaps.STEHE_FORCING) or not os.path.exists(
            _paths.STEHE_IMAGE_GLOBAL):
        pytest.skip("VIC's Stehekin sample is not present")


def _write(ds, work, name, mk, step, n):
    t = _axis(mk, (1949, 1, 1), n, **step)
    import xarray as xr
    ds.assign_coords(time=xr.CFTimeIndex(t)).to_netcdf(
        os.path.join(str(work), name + '.1949.nc'))


def _load(work, name, opts, daily):
    return tcase.load(_gaps._global(work, name, opts, daily), device='cpu',
                      log=lambda *a: None)


SUBDAILY = dict(MODEL_STEPS_PER_DAY='1', SNOW_STEPS_PER_DAY='24',
                RUNOFF_STEPS_PER_DAY='1')
DAILY = dict(MODEL_STEPS_PER_DAY='1', SNOW_STEPS_PER_DAY='1',
             RUNOFF_STEPS_PER_DAY='1')


@pytest.mark.reference
@pytest.mark.parametrize('cal, mk', [('NOLEAP', NOLEAP),
                                     ('360_DAY', D360)])
def test_case_load_steps_a_sub_daily_forcing_on_its_calendar(
        stehekin, tmp_path, cal, mk):
    import xarray as xr
    h = xr.open_dataset(_gaps.STEHE_FORCING).load()
    n = h.sizes['time']
    _write(h, tmp_path, 'hr', mk, dict(hours=1), n)
    c = _load(tmp_path, 'hr', dict(CALENDAR=cal), False)
    assert c.n_steps == n and isinstance(c.dates[0], mk)
    assert c.dates[-1] == mk(1949, 1, 10, 23)
    # the daily model step bins the same records on the calendar's days
    _write(h, tmp_path, 'hd', mk, dict(hours=1), n)
    c = _load(tmp_path, 'hd', dict(CALENDAR=cal, **SUBDAILY), False)
    assert c.n_steps == n // 24
    assert [(d.month, d.day) for d in c.dates][:2] == [(1, 1), (1, 2)]
    assert all(isinstance(d, mk) for d in c.dates)


@pytest.mark.reference
@pytest.mark.parametrize('cal, mk, end', [('NOLEAP', NOLEAP, ('3', '1')),
                                          ('360_DAY', D360, ('2', '30'))])
@pytest.mark.parametrize('step', [{}, DAILY])
def test_case_load_expands_a_daily_forcing_on_its_calendar(
        stehekin, tmp_path, cal, mk, end, step):
    d = _gaps._daily_file()
    _write(d, tmp_path, 'dy', mk, dict(days=1), d.sizes['time'])
    c = _load(tmp_path, 'dy', dict(CALENDAR=cal, ENDMONTH=end[0],
                                   ENDDAY=end[1], **step), True)
    assert isinstance(c.dates[-1], mk)
    assert c.n_steps == (60 if step else 60 * 24)
    last = c.dates[-1]
    assert (last.month, last.day) == (int(end[0]), int(end[1]))


@pytest.mark.reference
def test_a_noleap_run_is_the_gregorian_run_on_the_same_days(stehekin,
                                                            tmp_path):
    """1949 has the same 365 days on both calendars, so nothing but the
    stamps may differ: the outputs are equal to the last bit."""
    import xarray as xr
    h = xr.open_dataset(_gaps.STEHE_FORCING).load()
    h.to_netcdf(tmp_path / 'hg.1949.nc')
    _write(h, tmp_path, 'hn', NOLEAP, dict(hours=1), h.sizes['time'])
    ref = _load(tmp_path, 'hg', {}, False).run()
    out = _load(tmp_path, 'hn', dict(CALENDAR='NOLEAP'), False).run()
    checked = 0
    for k, v in ref.items():
        if torch.is_tensor(v) and v.dtype.is_floating_point and k in out:
            assert torch.equal(v, out[k]), k
            checked += 1
    assert checked > 20


@pytest.mark.reference
@pytest.mark.parametrize('step', [{}, SUBDAILY], ids=['hourly', 'daily-step'])
def test_a_state_file_on_a_noleap_run_is_refused_by_name(stehekin, tmp_path,
                                                         step):
    """The state file's time axis is proleptic Gregorian; the dates of the
    run were turned into numpy times first and failed with a TypeError. A
    NOLEAP run at a daily model step, whose dates were python dates, wrote a
    file all the same (its time 472 days off the one VIC writes on the
    calendar): it is refused too."""
    import xarray as xr
    from torchvic.io import state_file
    h = xr.open_dataset(_gaps.STEHE_FORCING).load()
    _write(h, tmp_path, 'hs', NOLEAP, dict(hours=1), h.sizes['time'])
    c = _load(tmp_path, 'hs', dict(CALENDAR='NOLEAP',
                                   STATENAME=str(tmp_path / 'st'),
                                   STATEYEAR='1949', STATEMONTH='1',
                                   STATEDAY='5', **step), False)
    with pytest.raises(ValueError, match='noleap calendar'):
        state_file.save_plan(c)


def _global_with(work, name, opts, daily, **extra):
    """`_gaps._global` plus keys the Stehekin global file does not carry."""
    p = _gaps._global(work, name, opts, daily)
    with open(p, 'a', encoding='utf-8') as fh:
        for k, v in extra.items():
            fh.write('%s %s\n' % (k, v))
    return p


def _gregorian_and_noleap(work, daily):
    """The Stehekin forcing, hourly or daily, written as 'g' (Gregorian) and
    'n' (NOLEAP) under `work`."""
    import xarray as xr
    src = (_gaps._daily_file() if daily else
           xr.open_dataset(_gaps.STEHE_FORCING).load())
    src.to_netcdf(os.path.join(str(work), 'g.1949.nc'))
    _write(src, work, 'n', NOLEAP, dict(days=1) if daily else dict(hours=1),
           src.sizes['time'])
    return src


@pytest.mark.reference
@pytest.mark.parametrize('daily', [False, True], ids=['hourly', 'daily'])
def test_output_force_on_a_noleap_forcing_is_refused_by_name(
        stehekin, tmp_path, daily):
    """OUTPUT_FORCE TRUE writes VIC 4.2.d's forcing files, which have one
    calendar: a cftime axis is refused by name (hourly and daily forcing),
    and the same forcing on the Gregorian calendar still gives a ForceCase."""
    _gregorian_and_noleap(tmp_path, daily)
    quiet = dict(device='cpu', log=lambda *a: None)
    c = tcase.load(_global_with(tmp_path, 'g', {}, daily,
                                OUTPUT_FORCE='TRUE'), **quiet)
    assert isinstance(c, tcase.ForceCase)
    with pytest.raises(ValueError, match='OUTPUT_FORCE TRUE writes the '
                       'forcing files of VIC 4.2.d, which has one calendar.*'
                       'noleap calendar'):
        tcase.load(_global_with(tmp_path, 'n', dict(CALENDAR='NOLEAP'), daily,
                                OUTPUT_FORCE='TRUE'), **quiet)


@pytest.mark.reference
@pytest.mark.parametrize('step', [{}, SUBDAILY], ids=['hourly', 'daily-step'])
def test_a_noleap_run_reads_a_state_file_as_the_gregorian_run_does(
        stehekin, tmp_path, step):
    """INIT_STATE reads a VIC state file: nothing it takes from the file
    depends on the run's calendar, so a NOLEAP run that starts from the file
    is the Gregorian run that starts from it, to the last bit of every float
    output field (1949 has the same 365 days on both calendars). The file is
    the Gregorian run's, written for 5 January, and both runs start there:
    the file's date is the run's start on either calendar, so neither run
    warns about it."""
    import warnings
    from torchvic.io import state_file
    _gregorian_and_noleap(tmp_path, False)
    g = _load(tmp_path, 'g', dict(STATENAME=str(tmp_path / 'st'),
                                  STATEYEAR='1949', STATEMONTH='1',
                                  STATEDAY='5', **step), False)
    path = state_file.save_state(g, state_file.save_plan(g),
                                 log=lambda *a: None)
    assert os.path.isfile(path)
    quiet = dict(device='cpu', log=lambda *a: None)
    outs = []
    for name, cal in (('g', {}), ('n', dict(CALENDAR='NOLEAP'))):
        c = tcase.load(_global_with(tmp_path, name,
                                    dict(STARTDAY='5', **cal, **step), False,
                                    INIT_STATE=path), **quiet)
        assert isinstance(c.dates[0], NOLEAP) == bool(cal)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            assert state_file.read_state_file(path, c)
            outs.append(c.run())
        assert not [x for x in w if 'INIT_STATE' in str(x.message)]
    ref, out = outs
    # the file is what the runs start from: a cold start is another run
    cold = tcase.load(_global_with(tmp_path, 'g', dict(STARTDAY='5', **step),
                                   False), **quiet).run()
    assert any(torch.is_tensor(v) and v.dtype.is_floating_point
               and k in cold and not torch.equal(v, cold[k])
               for k, v in ref.items())
    checked = 0
    for k, v in ref.items():
        if torch.is_tensor(v) and v.dtype.is_floating_point and k in out:
            assert torch.equal(v, out[k]), k
            checked += 1
    assert checked > 20


def _start_case(*dates):
    import types
    return types.SimpleNamespace(dates=list(dates))


def _file_state(when, calendar, units='days since 0001-01-01 00:00:00'):
    """A state's time as the file holds it: `when` in `calendar`."""
    return dict(path='st.nc', calendar=calendar, time_units=units,
                time=cftime.date2num(when, units, calendar=calendar))


def test_the_state_start_is_compared_in_the_calendars_of_file_and_run():
    """check_start compares dates: the file's time decoded in the file's
    calendar, the run's start in the run's. The numbers differ between
    calendars (472 days at 1949), the dates do not; a 360_day axis has a 30
    February that a Gregorian date cannot hold, and none of it stops a run."""
    import warnings
    from torchvic.io import state_file as sf

    def warned(case, st):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            sf.check_start(case, st)
        return [str(x.message) for x in w]

    # a file of VIC's own run on the noleap calendar, a noleap run
    d = NOLEAP(1949, 3, 1)
    assert warned(_start_case(d), _file_state(d, 'noleap')) == []
    # the file TorchVIC writes (proleptic Gregorian), read by a noleap run
    # that starts on the same date: the two numbers are 59 days apart, the
    # dates are the same
    st = _file_state(cftime.DatetimeProlepticGregorian(1949, 3, 1),
                     'proleptic_gregorian')
    assert st['time'] - _file_state(d, 'noleap')['time'] == 472
    assert warned(_start_case(d), st) == []
    assert warned(_start_case(datetime.datetime(1949, 3, 1)), st) == []
    # 30 February of a 360_day axis, in the file and as the run's start
    d = D360(1949, 2, 30, 12)
    assert warned(_start_case(d), _file_state(d, '360_day')) == []
    # a file in another unit than days
    d = NOLEAP(1949, 3, 1, 6)
    assert warned(_start_case(d), _file_state(
        d, 'noleap', 'hours since 1949-01-01 00:00:00')) == []
    # a different date is announced, with both dates named
    msg, = warned(_start_case(NOLEAP(1949, 1, 1)),
                  _file_state(NOLEAP(1949, 1, 5), 'noleap'))
    assert '1949-01-05 00:00:00 (noleap calendar)' in msg
    assert 'starts at 1949-01-01 00:00:00' in msg
    # the same fields on the Gregorian axis, as before
    msg, = warned(_start_case(datetime.datetime(1949, 1, 1)), st)
    assert '1949-03-01' in msg and '1949-01-01' in msg


# ---------------------------------------------------------------------------
# The streamed path (coupling/vic_stream.open_stream, what stream: auto picks
# for a large forcing) reads the same axes
# ---------------------------------------------------------------------------
def _stream(work, name, opts, daily):
    from torchvic.coupling.vic_stream import open_stream
    return open_stream(_gaps._global(work, name, opts, daily), 'cpu', DT,
                       stream=True, feed=False, log=lambda *a: None)


@pytest.mark.reference
@pytest.mark.parametrize('cal, mk, end', [('NOLEAP', NOLEAP, ('3', '1')),
                                          ('360_DAY', D360, ('2', '30'))])
@pytest.mark.parametrize('daily', [False, True], ids=['hourly', 'daily'])
def test_the_streamed_path_steps_on_the_forcing_calendar(
        stehekin, tmp_path, cal, mk, end, daily):
    """stream: true on a NOLEAP or 360_day forcing stopped with 'Cannot
    convert input [1949-01-01 00:00:00] of type DatetimeNoLeap to Timestamp'
    (hourly) or took Gregorian days of the daily forcing's axis: it steps on
    the dates case.load steps on, in the calendar's own type."""
    import xarray as xr
    src = (_gaps._daily_file() if daily else
           xr.open_dataset(_gaps.STEHE_FORCING).load())
    _write(src, tmp_path, 'st', mk, dict(days=1) if daily else dict(hours=1),
           src.sizes['time'])
    opts = dict(CALENDAR=cal)
    if daily:
        opts.update(ENDMONTH=end[0], ENDDAY=end[1])
    drv = _stream(tmp_path, 'st', opts, daily)
    assert type(drv).__name__ == 'StreamDriver'
    try:
        ref = _load(tmp_path, 'st', opts, daily)
        assert drv.dates == ref.dates
        assert all(isinstance(d, mk) for d in drv.dates)
        if daily:
            assert len(drv.dates) == 60 * 24
            assert drv.dates[-1] == mk(1949, int(end[0]), int(end[1]), 23)
        else:
            assert len(drv.dates) == 240
            assert drv.dates[-1] == mk(1949, 1, 10, 23)
    finally:
        drv.close()


@pytest.mark.reference
@pytest.mark.parametrize('daily', [False, True], ids=['hourly', 'daily'])
def test_a_streamed_noleap_run_is_the_gregorian_run_on_the_same_days(
        stehekin, tmp_path, daily):
    """The coupled run of a streamed NOLEAP forcing writes the history of
    the Gregorian run of the same 1949 days to the last bit; only the time
    bounds, encoded as days since 0001-01-01 of each calendar, differ, by one
    constant (the Gregorian leap days before 1949)."""
    import glob
    import xarray as xr
    from torchvic import TorchVIC
    _gregorian_and_noleap(tmp_path, daily)
    hist = {}
    for name, cal in (('g', None), ('n', 'NOLEAP')):
        opts = dict(CALENDAR=cal) if cal else {}
        if daily:
            opts.update(ENDMONTH='2', ENDDAY='28')
        out = tmp_path / ('out_' + name)
        m = TorchVIC.from_dict(dict(
            run=dict(device='cpu', log=False),
            modules=dict(vic=dict(
                global_param=_gaps._global(tmp_path, name, opts, daily),
                core='5.1.0', stream=True, window_days=3,
                forcing_feed=False)),
            output=dict(dir=str(out))))
        with torch.inference_mode():
            m.initialize()
            m.run()
            m.finalize()
        assert type(m.connector('vic').driver).__name__ == 'StreamDriver'
        hist[name] = {}
        for f in sorted(glob.glob(str(out / '*.nc'))):
            with xr.open_dataset(f, decode_times=False) as x:
                for v in x.data_vars:
                    hist[name][(os.path.basename(f), v)] = np.asarray(
                        x[v].values)
    g, n = hist['g'], hist['n']
    assert g and sorted(g) == sorted(n)
    for k in g:
        if k[1] == 'time_bnds':
            diff = n[k] - g[k]
            assert np.ptp(diff) == 0.0 and diff.flat[0] != 0.0, k
        else:
            assert np.array_equal(g[k], n[k], equal_nan=True), k


def _with_nrecs(path, nrecs):
    """The global file with NRECS in place of its end date."""
    out = []
    for ln in open(path, encoding='utf-8').read().splitlines():
        k = ln.split()[0] if ln.split() else ''
        if k in ('ENDYEAR', 'ENDMONTH', 'ENDDAY', 'NRECS'):
            continue
        out.append(ln)
    out.append('NRECS %d' % nrecs)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')


@pytest.mark.reference
@pytest.mark.parametrize('cal, mk', [('NOLEAP', NOLEAP), ('360_DAY', D360)])
def test_a_streamed_daily_nrecs_window_steps_on_the_forcing_calendar(
        stehekin, tmp_path, cal, mk):
    """A global file with NRECS has no end date: the stream's window is the
    NRECS steps from the start, and a NOLEAP or 360_day daily forcing steps
    on its own dates there as case.load does."""
    src = _gaps._daily_file()
    _write(src, tmp_path, 'nr', mk, dict(days=1), src.sizes['time'])
    opts = dict(CALENDAR=cal)
    p = _gaps._global(tmp_path, 'nr', opts, True)
    _with_nrecs(p, 72)            # three days at 24 steps a day
    from torchvic.coupling.vic_stream import open_stream
    drv = open_stream(p, 'cpu', DT, stream=True, feed=False,
                      log=lambda *a: None)
    assert type(drv).__name__ == 'StreamDriver'
    try:
        ref = tcase.load(p, device='cpu', dtype=DT)
        assert drv.dates == ref.dates
        assert len(drv.dates) == 72
        assert all(isinstance(d, mk) for d in drv.dates)
    finally:
        drv.close()
