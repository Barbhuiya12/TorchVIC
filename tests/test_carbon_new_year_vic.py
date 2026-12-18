"""The annual-NPP turnover across 1 January against VIC 5.1.0's own image
driver (vic_run.c:274-277, once per model step), on Walnut Gulch with the
carbon library of verification/make_variants.py, 3-hourly.

VIC writes a state file, the year's running total and last year's are
changed in it, and VIC and TorchVIC both run on from there across the new
year and write their state at the end of 31 December:

  * the file VIC writes after the last step of 31 December still holds the
    old year in AnnualNPP, and TorchVIC's file is the same;
  * from that file both give the same litterfall step by step: the old
    year's total on the first step of 1 January, then one step's production
    (VIC's turnover on every step of the day) for the rest of the year;
  * and the carbon pools that litterfall feeds agree.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

import _paths                                               # noqa: E402

sys.path.insert(0, os.path.join(_paths.REPO, 'verification'))
matrix = pytest.importorskip('matrix')

pytestmark = pytest.mark.reference

VARIANT = os.path.join(matrix.WORK, 'variants', 'wg_carbon')
if not (os.path.exists(os.path.join(VARIANT, 'forc.2008.nc'))
        and os.path.exists(matrix.VIC['5.1.0'])):
    pytest.skip('the Walnut Gulch carbon variant (verification/'
                'make_variants.py) or the pristine VIC 5.1.0 is absent',
                allow_module_level=True)

#: What the patched state file holds, gC m-2 (AnnualNPP, AnnualNPPPrev).
ANNUAL, PREV = 120.0, 50.0
POOLS = {'STATE_CLITTER': 500.0, 'STATE_CINTER': 2000.0,
         'STATE_CSLOW': 8000.0}


def _global(tmp, name, start, end, extra=()):
    case = dict(matrix.CASES['wgc'], forcing=os.path.join(tmp, 'forc', 'forc.'),
                start=start, end=end)
    matrix.CASES['_ny_' + name] = case
    r = dict(matrix.row('wgc', 'EB', CARBON='TRUE', VEGLIB_PHOTO='TRUE'),
             case='_ny_' + name)
    d = os.path.join(tmp, name)
    os.makedirs(os.path.join(d, 'out'))
    g = os.path.join(d, 'global.txt')
    with open(g, 'w', encoding='utf-8') as f:
        f.write(matrix.global_text(r, os.path.join(d, 'out'), d,
                                   matrix.outvars(full=True),
                                   extra_lines=list(extra)))
    return g, d


def _run(who, g, d):
    env = dict(os.environ, OMP_NUM_THREADS='2')
    if who == 'vic':
        cmd = [matrix.VIC['5.1.0'], '-g', g]
    else:
        env['PYTHONPATH'] = os.pathsep.join(
            [_paths.REPO] + env.get('PYTHONPATH', '').split(os.pathsep))
        cmd = [sys.executable, '-m', 'torchvic', 'run', g, '--core', '5.1.0',
               '--out', os.path.join(d, 'out')]
    r = subprocess.run(cmd, cwd=d, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, '%s failed:\n%s' % (who, r.stdout[-1500:])


def _state(d):
    import glob
    f = sorted(glob.glob(os.path.join(d, 'st*.nc')))
    assert f, 'no state file in ' + d
    return f[-1]


def _history(d):
    import glob
    import xarray as xr
    return xr.open_dataset(sorted(glob.glob(os.path.join(d, 'out', '*.nc')))[0])


def _patch(src, dst):
    """VIC's own state file with the year's running total, last year's and
    the three pools set (the sample's NPP is zero all winter, so the state
    carries what the turnover moves)."""
    import shutil
    import netCDF4
    shutil.copy(src, dst)
    ds = netCDF4.Dataset(dst, 'r+')
    for name, val in dict(POOLS, STATE_ANNUALNPP=ANNUAL,
                          STATE_ANNUALNPPPREV=PREV).items():
        a = ds[name][:]
        m = np.ma.getmaskarray(a)
        ds[name][:] = np.ma.array(np.where(m, 0.0, val), mask=m)
    ds.close()


def _pair(path):
    import netCDF4
    ds = netCDF4.Dataset(path)
    out = [np.ma.filled(ds[n][:].astype(float), np.nan)
           for n in ('STATE_ANNUALNPP', 'STATE_ANNUALNPPPREV')]
    ds.close()
    return [x[np.isfinite(x)] for x in out]


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    import xarray as xr
    tmp = str(tmp_path_factory.mktemp('ny'))
    # forcing for 2008 as it is, and four days of 2009 (the first four of
    # 2008, relabelled): the year changes inside the run
    os.makedirs(os.path.join(tmp, 'forc'))
    os.symlink(os.path.join(VARIANT, 'forc.2008.nc'),
               os.path.join(tmp, 'forc', 'forc.2008.nc'))
    with xr.open_dataset(os.path.join(VARIANT, 'forc.2008.nc'),
                         decode_times=False) as f:
        g9 = f.isel(time=slice(0, 4 * 8)).load()
    g9['time'] = ('time', np.arange(0, 4 * 24, 3, dtype='int32'),
                  dict(f.time.attrs, units='hours since 2009-01-01'))
    g9.to_netcdf(os.path.join(tmp, 'forc', 'forc.2009.nc'))

    # VIC to 31 December 00:00, whose state file is then patched
    g, d = _global(tmp, 'pre', (2008, 12, 26), (2008, 12, 30), extra=[
        'STATENAME %s/st' % os.path.join(tmp, 'pre'), 'STATEYEAR 2008',
        'STATEMONTH 12', 'STATEDAY 31', 'STATESEC 0'])
    _run('vic', g, d)
    init = os.path.join(tmp, 'init.nc')
    _patch(_state(d), init)

    out = {}
    for who in ('vic', 'torch'):
        # 31 December to 3 January in one run
        g, d = _global(tmp, who + '_year', (2008, 12, 31), (2009, 1, 3),
                       extra=['INIT_STATE %s' % init])
        _run(who, g, d)
        out[who + '_year'] = _history(d)
        # 31 December alone, the state written after its last step
        g, d = _global(tmp, who + '_end', (2008, 12, 31), (2008, 12, 31),
                       extra=['INIT_STATE %s' % init,
                              'STATENAME %s/st' % os.path.join(tmp, who + '_end'),
                              'STATEYEAR 2009', 'STATEMONTH 1', 'STATEDAY 1',
                              'STATESEC 0'])
        _run(who, g, d)
        out[who + '_pair'] = _pair(_state(d))
        # the new year from that file
        g, d = _global(tmp, who + '_from_file', (2009, 1, 1), (2009, 1, 3),
                       extra=['INIT_STATE %s' % _state(d)])
        _run(who, g, d)
        out[who + '_file'] = _history(d)
    return out


def test_the_state_written_on_31_december_is_vics(runs):
    for who in ('vic', 'torch'):
        annual, prev = runs[who + '_pair']
        assert annual.size and np.all(annual == ANNUAL), (who, annual)
        assert np.all(prev == PREV), (who, prev)


def test_litterfall_across_the_new_year_is_vics(runs):
    from torchvic.core import carbon
    v = runs['vic_year']['OUT_LITTERFALL'].values
    t = runs['vic_year']['OUT_LITTERFALL'].time.values
    first = [i for i, x in enumerate(t) if str(x)[:10] == '2009-01-01'][0]
    per_step = 86400.0 / 8
    feed = lambda x: x / (carbon.CONST_DDAYS_PER_YEAR * 86400.0 / per_step)
    assert np.allclose(v[:first], feed(PREV), rtol=1e-12)
    # VIC: the old year's total on the first step of 1 January, then the
    # previous step's production (zero: the sample's winter NPP is zero)
    assert np.allclose(v[first], feed(ANNUAL), rtol=1e-12)
    assert np.all(v[first + 1:] == 0.0)
    np.testing.assert_allclose(runs['torch_year']['OUT_LITTERFALL'].values, v,
                               rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('key', ['year', 'file'])
def test_the_pools_the_litterfall_feeds_are_vics(runs, key):
    for var, scale in (('OUT_CLITTER', 500.0), ('OUT_CINTER', 2000.0),
                       ('OUT_CSLOW', 8000.0), ('OUT_RHET', 1.0)):
        a = runs['vic_' + key][var].values
        b = runs['torch_' + key][var].values
        assert np.nanmax(np.abs(a - b)) < 1e-9 * scale, (key, var)


def test_the_new_year_from_the_state_file_is_the_continuous_run(runs):
    v, f = runs['vic_year'], runs['vic_file']
    np.testing.assert_array_equal(
        runs['torch_file']['OUT_LITTERFALL'].values,
        runs['torch_year']['OUT_LITTERFALL'].values[-f.sizes['time']:])
