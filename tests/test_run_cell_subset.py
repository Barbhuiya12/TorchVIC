"""A set-up whose run_cell selects fewer cells than the domain mask is valid.

VIC takes the active cells from `run_cell` in the parameter file and requires
only that they lie inside the domain mask (get_global_domain.c:53-78: a
log_err for run_cell == 1 where mask != 1, nothing for the reverse). So a
basin cut out of a larger masked region by zeroing run_cell runs the cells of
run_cell. The loaders built the domain from the mask alone, then refused the
parameter file because it selected another set, and the message named an
argument that load() has no way to pass.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402
from test_walnutgulch_image import _domain_file, _params_file  # noqa: E402


def _global_text(tmp_path, domain, params):
    p = tmp_path / 'subset.global'
    p.write_text('DOMAIN %s\nPARAMETERS %s\n' % (domain, params))
    return str(p)


def test_image_domain_takes_the_active_set_from_run_cell(tmp_path):
    from torchvic import case
    from torchvic.io.global_param import GlobalParam
    run = np.ones((3, 3))
    run[2, :] = 0                       # 6 of the 9 masked cells run
    d = _domain_file(tmp_path, np.ones((3, 3), dtype=int))
    p = _params_file(tmp_path, 3, 3, run_cell=run)
    dom = case.image_domain(GlobalParam(_global_text(tmp_path, d, p)))
    assert dom.n_active == 6 and dom.selected_on == 'run_cell'
    assert set(dom.rows) == {0, 1}      # the zeroed row is not carried


def test_image_domain_still_refuses_run_cell_outside_the_mask(tmp_path):
    from torchvic import case
    from torchvic.io.global_param import GlobalParam
    mask = np.ones((3, 3), dtype=int)
    mask[0, 0] = 0
    d = _domain_file(tmp_path, mask)
    p = _params_file(tmp_path, 3, 3, run_cell=np.ones((3, 3)))
    with pytest.raises(ValueError, match='mask'):
        case.image_domain(GlobalParam(_global_text(tmp_path, d, p)))


def _spy_loads(monkeypatch, path):
    """Record every `ncshare.read`/`read_vars` call on `path` and the data
    variables of every dataset `Dataset.load` is called on."""
    import xarray as xr
    from torchvic.io import ncshare
    calls, loaded = [], []
    real_read, real_vars, real_load = (ncshare.read, ncshare.read_vars,
                                       xr.Dataset.load)

    def read(p, **kw):
        calls.append(('read', os.fspath(p)))
        return real_read(p, **kw)

    def read_vars(p, names, **kw):
        calls.append(('read_vars', os.fspath(p), tuple(names)))
        return real_vars(p, names, **kw)

    def load(self, **kw):
        loaded.append(set(self.data_vars))
        return real_load(self, **kw)

    monkeypatch.setattr(ncshare, 'read', read)
    monkeypatch.setattr(ncshare, 'read_vars', read_vars)
    monkeypatch.setattr(xr.Dataset, 'load', load)
    return calls, loaded


def test_image_domain_reads_only_run_cell_from_a_parameter_file_path(
        tmp_path, monkeypatch):
    """A parameter file inflates to gigabytes on a large domain and the
    domain wants one field of it. Given a path it must read `run_cell` and
    nothing else, and leave no handle open."""
    from torchvic.io import ncshare
    from torchvic.io.domain import ImageDomain
    run = np.ones((3, 3))
    run[2, :] = 0
    d = _domain_file(tmp_path, np.ones((3, 3), dtype=int))
    p = _params_file(tmp_path, 3, 3, run_cell=run)
    others = {'off_gmt', 'elev', 'depth'}
    calls, loaded = _spy_loads(monkeypatch, p)
    dom = ImageDomain(d, params=p)
    assert dom.n_active == 6 and dom.selected_on == 'run_cell'
    seen = set().union(*loaded)
    assert 'run_cell' in seen and not (seen & others), sorted(seen)
    assert [c for c in calls if c[1] == p] == [('read_vars', p, ('run_cell',))]
    # no handle on this file (other tests' files may still be shared)
    real = os.path.realpath(p)
    assert not [k for k in ncshare._OPEN if k[0] == real]
    # the same active set as from a dataset the caller opened
    import xarray as xr
    with xr.open_dataset(p) as pds:
        ref = ImageDomain(d, params=pds)
    assert np.array_equal(dom.rows, ref.rows) and \
        np.array_equal(dom.cols, ref.cols)
    assert np.array_equal(dom.run_cell, ref.run_cell)


def test_image_domain_passes_an_open_parameter_dataset_through(
        tmp_path, monkeypatch):
    """A dataset the caller already holds (a whole-domain file loaded once)
    is used as it is: nothing is read from disk and none of it is loaded."""
    import xarray as xr
    from torchvic.io.domain import ImageDomain
    d = _domain_file(tmp_path, np.ones((3, 3), dtype=int))
    p = _params_file(tmp_path, 3, 3, run_cell=np.ones((3, 3)))
    calls, loaded = _spy_loads(monkeypatch, p)
    with xr.open_dataset(p) as pds:
        dom = ImageDomain(d, params=pds)
    assert dom.n_active == 9 and dom.selected_on == 'run_cell'
    assert not [c for c in calls if c[1] == p]
    assert not (set().union(*loaded) & {'run_cell', 'off_gmt', 'elev',
                                        'depth'})


def test_image_domain_names_a_parameter_file_without_run_cell(tmp_path):
    import xarray as xr
    from torchvic.io.domain import ImageDomain
    d = _domain_file(tmp_path, np.ones((3, 3), dtype=int))
    p = str(tmp_path / 'norun.nc')
    xr.Dataset({'elev': (('lat', 'lon'), np.zeros((3, 3)))}).to_netcdf(p)
    with pytest.raises(ValueError, match='no run_cell variable'):
        ImageDomain(d, params=p)


# ---------------------------------------------------------------------------
# Through the case loader, on VIC's Stehekin sample (16 cells, run_cell = mask)
# ---------------------------------------------------------------------------
STEHE_PARAMS = os.path.join(_paths.SAMPLES, 'image', 'Stehekin', 'parameters',
                            'Stehekin_test_params_20160327.nc')


@pytest.fixture
def stehekin(monkeypatch):
    monkeypatch.setenv('test_data_dir', _paths.SAMPLES)
    if not os.path.exists(STEHE_PARAMS) or not os.path.exists(
            _paths.STEHE_IMAGE_GLOBAL):
        pytest.skip("VIC's Stehekin sample is not present")


def _stehekin_global(work, name, params=None):
    """The Stehekin image global file relocated into `work`, two days long
    and without snow bands, naming `params` as its parameter file when given.
    relocated_global writes under _paths' temporary directory, where other
    tests have their own copy; it is pointed at `work` so that this one is
    not written over theirs."""
    keep = _paths._tmpdir
    _paths._tmpdir = lambda: str(work)
    try:
        g = _paths.relocated_global(
            _paths.STEHE_IMAGE_GLOBAL,
            set_options=dict(SNOW_BAND='FALSE', ENDMONTH='1', ENDDAY='2'))
    finally:
        _paths._tmpdir = keep
    out = []
    for ln in open(g, encoding='utf-8').read().splitlines():
        w = ln.split()
        if params is not None and w and w[0] == 'PARAMETERS':
            ln = 'PARAMETERS %s' % params
        out.append(ln)
    p = os.path.join(str(work), name)
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')
    return p


def _subset_global(work, dropped):
    """The Stehekin image global file with run_cell zero at the `dropped`-th
    active cell, the mask unchanged; and that cell's (row, column)."""
    import xarray as xr
    ds = xr.open_dataset(STEHE_PARAMS).load()
    rc = ds['run_cell'].values.copy()
    idx = np.argwhere(rc == 1)[dropped]
    rc[idx[0], idx[1]] = 0
    ds['run_cell'].values[:] = rc
    pf = os.path.join(str(work), 'params_subset.nc')
    ds.to_netcdf(pf)
    return (_stehekin_global(work, 'subset.global', pf),
            tuple(int(i) for i in idx))


@pytest.mark.reference
def test_case_load_runs_the_run_cell_set_inside_a_larger_mask(stehekin,
                                                              tmp_path):
    from torchvic import case
    full = case.load(_stehekin_global(tmp_path, 'full.global'), device='cpu',
                     log=lambda *a: None)
    g, cell = _subset_global(tmp_path, 3)
    sub = case.load(g, device='cpu', log=lambda *a: None)
    assert full.dom.n_active == 16
    assert sub.dom.n_active == 15 and sub.dom.selected_on == 'run_cell'
    assert int((sub.dom.mask > 0).sum()) == 16      # the mask is unchanged
    keep = [i for i in range(16)
            if (full.dom.rows[i], full.dom.cols[i]) != cell]
    assert len(keep) == 15
    assert np.array_equal(sub.dom.lat, full.dom.lat[keep])
    assert np.array_equal(sub.dom.lon, full.dom.lon[keep])
    # cells are independent, so the 15 that run give what they gave among 16
    a, b = full.run(), sub.run()
    for k in ('runoff', 'baseflow', 'swe', 'et'):
        assert b[k].shape[-1] == 15
        assert float((a[k][..., keep] - b[k]).abs().max()) <= 1e-12, k


@pytest.mark.reference
def test_the_stream_driver_runs_the_run_cell_set(stehekin, tmp_path):
    import torch
    from torchvic.coupling import vic_stream
    g, _ = _subset_global(tmp_path, 3)
    d = vic_stream.open_stream(g, 'cpu', torch.float64, stream=True,
                               log=lambda *a: None)
    assert d is not None and d.n_cells == 15
    assert d.dom.n_active == 15 and d.dom.selected_on == 'run_cell'


def _history_arrays(d):
    import glob
    import xarray as xr
    out = {}
    for f in sorted(glob.glob(os.path.join(str(d), '*.nc'))):
        with xr.open_dataset(f) as x:
            for v in x.data_vars:
                out[(os.path.basename(f), v)] = np.asarray(x[v].values)
    return out


@pytest.mark.reference
def test_the_forcing_readers_run_the_run_cell_set(stehekin, tmp_path):
    """A stream whose forcing is read by the reader processes
    (forcing_feed: true) cuts the same 15 cells as the driver does and
    writes the history the prefetch thread (forcing_feed: false) writes."""
    import torch
    from torchvic.coupling import TorchVIC
    g, (r, c) = _subset_global(tmp_path, 3)
    runs = {}
    for feed in (False, True):
        d = tmp_path / ('feed_%s' % feed)
        m = TorchVIC.from_dict(dict(
            run=dict(device='cpu', log=False),
            modules=dict(vic=dict(global_param=g, core='5.1.0', stream=True,
                                  window_days=1, forcing_feed=feed)),
            output=dict(dir=str(d))))
        with torch.inference_mode():
            m.initialize()
            m.run()
            m.finalize()
        drv = m.connector('vic').driver
        assert type(drv).__name__ == 'StreamDriver'
        assert drv.feed_on is feed and drv.n_cells == 15
        assert all(b['ok'] for b in m.ledger.balances)
        runs[feed] = _history_arrays(d)
    a, b = runs[False], runs[True]
    assert a and sorted(a) == sorted(b)
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    runoff = [v for (f, n), v in b.items() if n == 'OUT_RUNOFF']
    assert runoff
    for v in runoff:
        assert int(np.isfinite(v[0]).sum()) == 15
        assert not np.isfinite(v[..., r, c]).any()


@pytest.mark.reference
def test_a_sharded_run_writes_the_run_cell_set(stehekin, tmp_path):
    """The shards cut the run_cell cells and the files are merged over the
    same set; the cell that is not run is not written."""
    import netCDF4
    from torchvic import cli
    g, (r, c) = _subset_global(tmp_path, 3)   # hourly OUT_RUNOFF, OUT_SWE
    outs = {}
    for tag, gpus in (('one', None), ('two', 2)):
        out = str(tmp_path / tag)
        argv = ['run', g, '--device', 'cpu', '--out', out, '--quiet',
                '--core', '5.1.0']
        if gpus:
            argv += ['--gpus', str(gpus)]
        assert cli.main(argv) == 0
        files = sorted(f for f in os.listdir(out) if f.endswith('.nc'))
        assert files
        outs[tag] = [os.path.join(out, f) for f in files]
    assert len(outs['one']) == len(outs['two'])
    for fa, fb in zip(outs['one'], outs['two']):
        with netCDF4.Dataset(fa) as da, netCDF4.Dataset(fb) as db:
            for k in ('OUT_RUNOFF', 'OUT_SWE'):
                u, v = np.ma.filled(da[k][:], np.nan), np.ma.filled(
                    db[k][:], np.nan)
                assert np.array_equal(np.isfinite(u), np.isfinite(v)), k
                ok = np.isfinite(u)
                assert not np.isfinite(u[..., r, c]).any(), k
                assert int(np.isfinite(u[0]).sum()) == 15, k
                assert np.abs(u[ok] - v[ok]).max() <= 1e-12, k


@pytest.mark.reference
def test_the_groundwater_connector_reads_the_run_cell_cells(stehekin,
                                                            tmp_path):
    from torchvic.coupling.connectors.groundwater import domain_from_global
    g, _ = _subset_global(tmp_path, 3)
    dom = domain_from_global(g)
    assert dom.n_active == 15 and dom.selected_on == 'run_cell'


# ---------------------------------------------------------------------------
# The forcing readers form the domain as case.load does, on UW-Hydro's own
# Walnut Gulch sample, whose global file names the parameter file
# `parameters.WalnutGulch...` where the file is `params.WalnutGulch...`
# ---------------------------------------------------------------------------
WG_GLOBAL = os.path.join(_paths.SAMPLE_DATA, 'image', 'WalnutGulch',
                         'parameters', 'global_param.WalnutGulch.L2015.txt')


@pytest.mark.parametrize('root_given_by', ['VIC_SAMPLE_DATA',
                                           'TORCHVIC_SAMPLE_DATA',
                                           'sample_data'])
def test_the_forcing_readers_repair_the_samples_path_typos(root_given_by,
                                                           monkeypatch):
    """Walnut Gulch streamed with the reader processes finishes and gives
    the final state of the prefetch thread. The readers parse the global
    file themselves; they once opened the typo'd parameter file name as
    written (the run died with "forcing feed aborted") and, given the sample
    root by anything but $VIC_SAMPLE_DATA, left ${VIC_SAMPLE_DATA} in the
    path unresolved."""
    import torch
    from torchvic.coupling import TorchVIC
    if not os.path.exists(WG_GLOBAL):
        pytest.skip('the Walnut Gulch sample data is not present')
    for k in ('VIC_SAMPLE_DATA', 'TORCHVIC_SAMPLE_DATA'):
        monkeypatch.delenv(k, raising=False)
    cfg = dict(core='5.1.0', stream=True, window_days=3)
    if root_given_by == 'sample_data':
        cfg['sample_data'] = _paths.SAMPLE_DATA
    else:
        monkeypatch.setenv(root_given_by, _paths.SAMPLE_DATA)
    states = {}
    for feed in (False, True):
        m = TorchVIC.from_dict(dict(
            run=dict(device='cpu', log=False),
            modules=dict(vic=dict(global_param=WG_GLOBAL, forcing_feed=feed,
                                  **cfg))))
        with torch.inference_mode():
            m.initialize()
            m.run()
            m.finalize(write=False)
        drv = m.connector('vic').driver
        assert type(drv).__name__ == 'StreamDriver'
        assert drv.feed_on is feed and drv.n_cells == 15
        assert all(b['ok'] for b in m.ledger.balances)
        states[feed] = m.connector('vic').state

    def flat(d, pre=''):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, pre + k + '.')
            elif torch.is_tensor(v):
                yield pre + k, v
    a, b = dict(flat(states[False])), dict(flat(states[True]))
    assert a and sorted(a) == sorted(b)
    for k in a:
        assert torch.equal(a[k], b[k]), k
