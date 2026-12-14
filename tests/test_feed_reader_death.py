# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Siddik Barbhuiya
"""Forcing feed: a reader killed by a signal ends the wait with an error, and
the reader resolves ${VIC_SAMPLE_DATA} like the driver does. No data needed."""
import multiprocessing as mp
import os
import signal
import time

import numpy as np
import pytest
import torch

from torchvic.parallel import feed


def _sleeper():
    time.sleep(120)


def test_killed_reader_does_not_hang(tmp_path):
    ctx = mp.get_context('fork')
    fd = feed.Feed(ctx, 'unused', [(0, 4), (4, 8)], ['tair', 'prec'],
                   [np.arange(3)], [np.arange(3)], str(tmp_path))
    procs = [ctx.Process(target=_sleeper, daemon=True) for _ in range(2)]
    for k, p in enumerate(procs):
        p.start()
        fd.register(k, p.pid)
    os.kill(procs[1].pid, signal.SIGKILL)
    pre = feed.SharedWindows(fd, 0, 'cpu', torch.float64, depth=2)
    t0 = time.time()
    with pytest.raises(RuntimeError, match='died'):
        for _ in pre:
            pass
    assert time.time() - t0 < 20
    procs[0].kill()
    pre.close()


def test_reader_passes_sample_data(tmp_path, monkeypatch):
    import torchvic.io.global_param as g
    seen = {}

    class GP(object):
        def __init__(self, path, sample_data=None):
            seen['sd'] = sample_data
            raise ValueError('stop')

    monkeypatch.setattr(g, 'GlobalParam', GP)
    ctx = mp.get_context('fork')
    fd = feed.Feed(ctx, 'unused', [(0, 4)], ['tair'], [np.arange(2)],
                   [np.arange(2)], str(tmp_path), sample_data='/sd')
    with pytest.raises(ValueError):
        feed.reader(fd, 0)
    assert seen['sd'] == '/sd' and fd.abort.is_set()
