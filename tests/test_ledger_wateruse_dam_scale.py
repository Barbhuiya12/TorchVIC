# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Siddik Barbhuiya
"""The local water-use row takes the dams' storage into its tolerance.

The local dams' withdrawal is a difference of two storages, so its rounding
is relative to the storage held (not to the withdrawn water). A reservoir
that holds far more water than a day's use put the row's rounding above a
tolerance made from the flows alone (R = 2.4e-8 m3 against 1.9e-8 m3 on
7e3 m3 of flow, Nandgaon cold start). The row's scale now includes the
local dams' storage, as the dams' own row does."""
import copy

import pytest

torch = pytest.importorskip('torch')

import test_vicwur_connectors as T                           # noqa: E402

BIG_HM3 = 4.0e5            # the local dam's capacity: 4e11 m3


def _run_big_dam(monkeypatch, device):
    orig = T.module_cfgs

    def cfgs(use=T.NAMES, group='tv21a', local_mode='exact'):
        c = copy.deepcopy(orig(use, group, local_mode))
        c['vicwur_dams']['dams']['capacity'][2] = BIG_HM3
        return c
    monkeypatch.setattr(T, 'module_cfgs', cfgs)
    return T.run(device)[0]


def _local_rows(m):
    return [r for r in m.ledger.balances
            if r['module'] == 'vicwur_wateruse_local']


def test_local_row_scale_includes_dam_storage(monkeypatch):
    m = _run_big_dam(monkeypatch, 'cpu')
    rows = _local_rows(m)
    assert all(r['ok'] for r in rows), [
        (r['residual'], r['tolerance']) for r in rows if not r['ok']]
    # the local dam is withdrawn from, and its storage sets the tolerance:
    # 4 eps n_terms x 4e11 m3 is far above the flows' share
    assert sum(r.get('detail_dam_withdrawn', 0.0) for r in rows) > 0
    flows = [abs(r['I_ext']) + abs(r['Q_out']) + abs(r['E_other'])
             for r in rows]
    assert max(r['tolerance'] / max(f, 1.0)
               for r, f in zip(rows, flows)) > 1e-9
    assert all(r['tolerance'] > 4 * 2.2e-16 * 1.0e11 for r in rows[2:])
