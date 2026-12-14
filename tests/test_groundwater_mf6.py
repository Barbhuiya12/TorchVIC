"""Groundwater engine against MODFLOW 6 6.7.0 reference runs.

References are produced by <data root>/verification/gw_engine/mf6_ref.py
(MODFLOW 6 examples ex-gwf-twri01 and ex-gwf-fhb as published, and generic
cases driven through libmf6) and read from TORCHVIC_GW_REF (default
<data root>/verification/gw_engine/ref). Tolerances follow the closure set in
both solvers (IMS dvclose 1e-9 / 1e-10): heads 1e-7 (model length unit),
package budget terms 1e-9 of the step's total inflow. Measured (2026-10-14):
twri 4.2e-8 ft, fhb 2.7e-11 m, mixed 2.7e-10 m, latlon 1.5e-11 m.
The isc case (synthetic ISC aquifer, 365 daily steps, CPU) reaches 3.7e-9 m
(IMS_LATLON closure), 3.4e-9 m (connector closure) and 7.0e-9 m (engine
defaults); it is marked reference and slow.
"""
import os
import _paths  # noqa: E402

import numpy as np
import pytest
import torch

import groundwater_cases as gc

REF = _paths.env_path(('TORCHVIC_GW_REF',), 'verification/gw_engine/ref')


def _ref(name):
    p = os.path.join(REF, name + '.npz')
    if not os.path.exists(p):
        pytest.skip(f'MODFLOW 6 reference {p} absent (run mf6_ref.py)')
    return dict(np.load(p))


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('name', ['twri', 'fhb', 'mixed', 'latlon'])
@pytest.mark.parametrize('precond', ['jacobi', 'rbgs'])
@pytest.mark.parametrize('device', DEVICES)
def test_against_mf6(name, precond, device):
    ref = _ref(name)
    c = getattr(gc, name)()
    m = gc.build_engine(c, device=device, precond=precond)
    heads, bud, res = gc.run_engine(c, m)
    assert heads.shape == ref['heads'].shape
    dh, db = gc.compare(heads, bud, ref, official=c['kind'] == 'official')
    assert dh <= 1e-7, dh
    for k, v in db.items():
        assert v <= 1e-9, (k, v)
    # water balance closure per step (percent discrepancy)
    for r in res:
        assert abs(r.discrepancy()[1]) < 1e-6


@pytest.mark.reference
@pytest.mark.slow
@pytest.mark.parametrize('closure', ['tested', 'connector', 'engine'])
def test_isc_aquifer_against_mf6(closure):
    """The synthetic ISC aquifer (groundwater_cases.isc: one aquifer cell per
    VIC cell of the ISC domain, 112,825 active cells, wells, rivers, drains,
    coastal GHB and EVT, seasonal recharge and pumping, 365 daily steps)
    against the MODFLOW 6 reference ref/isc.npz (run with IMS_LATLON). The
    engine runs under three closures: the tested one (IMS_LATLON), the lumped
    connector's and the engine's defaults. The aquifer is synthetic, not
    derived from VIC inputs. CPU only; minutes per closure."""
    ref = _ref('isc')
    dom = _ref('isc_domain')
    c = gc.isc(dom['lat'], dom['lon'], dom['mask'], dom['area'], dom['elev'])
    m = gc.build_engine(c, device='cpu', **gc.closure_sets()[closure])
    heads, bud, res = gc.run_engine(c, m)
    assert heads.shape == ref['heads'].shape
    dh, db = gc.compare(heads, bud, ref)
    disc = max(abs(r.discrepancy()[1]) for r in res)
    print('isc %s: %d active cells, %d steps, max |dh| vs MODFLOW 6 %.3e m, '
          'budget terms %s, max |discrepancy| %.1e %%' % (
              closure, int(m.idomain.sum()), heads.shape[0], dh,
              ' '.join('%s %.1e' % kv for kv in db.items()), disc))
    assert dh <= 1e-7, dh
    for k, v in db.items():
        assert v <= 1e-9, (k, v)
    assert disc < 1e-6, disc
