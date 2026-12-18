# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Siddik Barbhuiya
"""vicwur_landuse restart: the active tiles (the parameter file's Cv > 0, the
C's nv_active) survive a checkpoint.

VIC's mosaic Cv is overwritten with the Cv in force at every step the land
use is applied, so a run restarted after a record that closed a tile built
its statics from that Cv: the tile was no longer active, and the next record
with Cv > 0 on it failed the forcing check (fatal_map), a step the continuous
run passes.  The checkpoint holds the parameter Cv; a checkpoint without it
(older format) loads and keeps the earlier behaviour.
"""
import types

import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling.connectors.vicwur_landuse import \
    VicWurLanduseConnector as C                                   # noqa


def _group(mos_cv):
    mos = types.SimpleNamespace(cv=mos_cv, overstory=None)
    n = mos_cv.shape[0]
    lay = dict(n_cell=n, bands=None, area_fract=torch.ones(n, 1,
                                                           dtype=torch.float64))
    return types.SimpleNamespace(
        vic=types.SimpleNamespace(driver=types.SimpleNamespace(
            mosaic=lambda: mos)),
        layout=lambda: lay, cell_rows=lambda x: torch.as_tensor(x),
        roles={}), mos


def _conn(g):
    c = object.__new__(C)
    c.group, c.dev, c.N, c.pbare = g, torch.device('cpu'), g.layout()['n_cell'], \
        None
    c.cv = c._forced = c._frozen = c._st = c._cv0 = None
    c._due = False
    c._pending = c._bad = None
    c._acc = {}
    return c


def test_active_tiles_come_from_the_parameter_cv_after_a_restart():
    par = torch.tensor([[.5, .3, .2, 0.], [.4, .4, .2, 0.]],
                       dtype=torch.float64)
    g1, _ = _group(par.clone())
    a = _conn(g1)
    assert a._statics()['active'].equal(par > 0)
    # a record closed tile 1 of cell 0; VIC's mosaic now holds the Cv in force
    force = torch.tensor([[.7, 0., .3, 0.], [.4, .4, .2, 0.]],
                         dtype=torch.float64)
    a.cv = force
    blob = a.save_state()
    assert blob['cv0'].equal(par)
    g2, _ = _group(force.clone())
    b = _conn(g2)
    b.load_state(blob)
    S = b._statics()
    assert S['active'].equal(par > 0) and S['cv0'].equal(par)
    # an older checkpoint (no cv0) loads and falls back to the mosaic's Cv
    old = {k: v for k, v in blob.items() if k != 'cv0'}
    g3, _ = _group(force.clone())
    c = _conn(g3)
    c.load_state(old)
    assert c._statics()['active'].equal(force > 0)
