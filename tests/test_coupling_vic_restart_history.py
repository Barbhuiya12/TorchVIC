"""A run restarted from a checkpoint writes the history of the period it ran.

The checkpoint holds VIC's state, not the history already written, so the
restarted run's streams start at the restart date (as VIC's image driver
does on a restart) and every record carries the time stamp of the data in
it. 0.4.10 stamped the post-restart data with the dates of the start of the
run and padded the rest with NaN (streamed), or stopped with a length
error after the whole restarted run (not streamed).
"""
import glob
import os
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
xr = pytest.importorskip('xarray')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_coupling_vic import STEHE, _need_stehe, _stehe_env   # noqa: E402,F401
from torchvic.coupling import TorchVIC                          # noqa: E402

pytestmark = pytest.mark.reference

DAY = 86400.0


def _run(out, stream, until=None, checkpoint=None, load=None):
    vic = dict(global_param=STEHE, core='5.1.0', window_days=2, stream=stream)
    m = TorchVIC.from_dict(dict(run=dict(device='cpu', log=False),
                                modules=dict(vic=vic),
                                output=dict(dir=str(out))))
    with torch.inference_mode():
        m.initialize()
        if load is not None:
            m.load_checkpoint(load)
        m.run(until=until) if until else m.run()
        ck = m.save_checkpoint(checkpoint) if checkpoint else None
    return m, ck


def _files(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(str(d), 'fluxes.*.nc'))):
        out[os.path.basename(f)] = f
    return out


@pytest.mark.parametrize('stream', [True, False])
def test_restarted_history_carries_the_time_of_its_data(stream, tmp_path):
    _need_stehe()
    a, _ = _run(tmp_path / 'a', stream)
    a.finalize()
    b, ck = _run(tmp_path / 'b0', stream, until=4 * DAY,
                 checkpoint=str(tmp_path / 'vic.pt'))
    b.finalize(write=False)
    r, _ = _run(tmp_path / 'r', stream, load=ck)
    r.finalize()                      # 0.4.10: ValueError when not streamed
    fa, fr = _files(tmp_path / 'a'), _files(tmp_path / 'r')
    assert fa and fr
    xa = xr.open_dataset(next(iter(fa.values())))
    xrr = xr.open_dataset(next(iter(fr.values())))
    ta, tr = xa['time'].values, xrr['time'].values
    # the restarted file starts at the restart date and ends with the run
    assert len(tr) == len(ta) - 4 * 24      # 24 steps a day, 4 days done
    assert abs(tr[0] - ta[4 * 24]) < np.timedelta64(1, 's')
    assert abs(tr[-1] - ta[-1]) < np.timedelta64(1, 's')
    ms = np.timedelta64(500, 'ms')              # stamps carry us round-off
    idx = np.searchsorted(ta, tr - ms)
    assert (np.abs(ta[idx] - tr) < np.timedelta64(1, 's')).all()
    checked = 0
    for v in xa.data_vars:
        if 'time' not in xa[v].dims or v not in xrr.data_vars:
            continue
        want = np.asarray(xa[v].values)[idx]
        got = np.asarray(xrr[v].values)
        assert np.array_equal(want, got, equal_nan=True), v
        checked += 1
    assert checked > 3
    # NaN only where the grid has no active cell, in every record (0.4.10
    # padded the records after the data with NaN)
    nan = np.isnan(np.asarray(xrr['OUT_AIR_TEMP'].values))
    assert (nan == nan[0]).all() and not nan.all()
