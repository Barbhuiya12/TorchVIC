"""`torchvic run --gpus N` and the parameter file's run_cell.

VIC runs the cells the parameter file's `run_cell` selects and stops where the
domain file's mask does not contain them (get_global_domain.c:53-78). The
single run compares the two (ImageParams) and refuses a file whose run_cell
set differs from the mask's. A sharded run cuts the mask's active cells into
pieces, so the same file has to be refused before the pieces are run: a file
with run_cell zero in one cell of a mask that selects it must not run all the
mask's cells with exit status 0.

CPU processes stand in for the GPUs (--device cpu); the code path is the same.
Walnut Gulch, 15 cells, three days.
"""
import os
import re
import shutil

import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('xarray')
netCDF4 = pytest.importorskip('netCDF4')

import _paths                                               # noqa: E402
from torchvic import cli                                    # noqa: E402
from torchvic.parallel import shard                         # noqa: E402

SD = _paths.SAMPLE_DATA
WG = os.path.join(SD, 'image', 'WalnutGulch', 'parameters')
GLOBAL = os.path.join(WG, 'global_param.WalnutGulch.L2015.txt')
PARAMS = os.path.join(WG, 'params.WalnutGulch.L2015.0.0625_deg.nc')

pytestmark = pytest.mark.skipif(
    not (os.path.exists(GLOBAL) and os.path.exists(PARAMS)),
    reason='VIC sample data not present (docs/downloads/data.md)')


def _setup(tmp_path, zero_cell=None):
    """A Walnut Gulch global file over a copy of the parameter file; with
    `zero_cell` = (row, col) that cell's run_cell is set to 0 in the copy
    while the domain mask keeps selecting it."""
    p = str(tmp_path / 'params.nc')
    shutil.copy(PARAMS, p)
    if zero_cell is not None:
        with netCDF4.Dataset(p, 'a') as ds:
            assert ds['run_cell'][zero_cell] == 1
            ds['run_cell'][zero_cell] = 0
    res = tmp_path / 'res'
    res.mkdir()
    txt = open(GLOBAL, encoding='utf-8').read()
    txt = txt.replace('${VIC_SAMPLE_DATA}', SD)
    txt = txt.replace('${VIC_SAMPLE_RESULTS}', str(res))
    txt = re.sub(r'(?m)^PARAMETERS\s+\S+', 'PARAMETERS ' + p, txt)
    txt = re.sub(r'(?m)^ENDDAY\s+\d+', 'ENDDAY 3', txt)
    g = str(tmp_path / 'global.txt')
    with open(g, 'w', encoding='utf-8') as fh:
        fh.write(txt)
    return g


def _run(g, out, gpus=None):
    os.makedirs(out, exist_ok=True)
    argv = ['run', g, '--device', 'cpu', '--out', out, '--quiet',
            '--core', '5.1.0']
    if gpus:
        argv += ['--gpus', str(gpus)]
    return cli.main(argv)


def _cells_with_data(out):
    import glob
    fs = sorted(glob.glob(os.path.join(out, '*.nc')))
    assert fs
    with netCDF4.Dataset(fs[0]) as ds:
        a = np.ma.filled(ds['OUT_PREC'][:], np.nan)
    return int(np.isfinite(a[0]).sum())


def test_run_cell_subset_of_the_mask_runs_its_cells_in_the_single_run(
        tmp_path):
    # as VIC (get_global_domain.c:70-78): the run_cell set is run
    g = _setup(tmp_path, zero_cell=(0, 0))
    out = str(tmp_path / 'out')
    assert _run(g, out) == 0
    assert _cells_with_data(out) == 14


def test_run_cell_subset_of_the_mask_runs_its_cells_when_sharded(
        tmp_path):
    # the shards cut the run_cell set, as the single run runs it
    g = _setup(tmp_path, zero_cell=(0, 0))
    out = str(tmp_path / 'out')
    assert _run(g, out, gpus=2) == 0
    assert _cells_with_data(out) == 14


def test_run_cell_equal_to_the_mask_runs_every_cell_when_sharded(tmp_path):
    g = _setup(tmp_path)
    one, two = str(tmp_path / 'one'), str(tmp_path / 'two')
    assert _run(g, one) == 0
    assert _run(g, two, gpus=2) == 0
    assert _cells_with_data(one) == _cells_with_data(two) == 15


def test_a_second_domain_in_one_shard_is_refused():
    from torchvic.io.domain import ImageDomain
    dom = os.path.join(WG, 'domain.WalnutGulch.0.0625_deg.nc')
    with shard.sharded(0, 2) as info:
        ImageDomain(dom)
        assert info['n_full'] == 15
        with pytest.raises(RuntimeError, match='two domains'):
            ImageDomain(dom)
