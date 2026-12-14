"""Dry convertible cells: the water a cell takes out of the books when it goes
dry (the standard formulation, no rewetting, as MODFLOW 6) is reported by the
engine and booked by the lumped connector, instead of leaving the ledger
silently.

Engine: recharge on a column whose cells are all dry is not applied, and the
volume a cell holds above its bottom when it dries appears in no budget term.
`StepResult.dry` carries both, so that

    heads-based storage change = budget storage change - dried storage
    recharge handed in = RCH in + dropped recharge

Connector: the recharge the aquifer could not take stays in `I_ext` (it was
delivered) and leaves again as `E_other`; `dS` is the storage change of the
heads. The module and coupled rows close with the loss named."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths                                            # noqa: E402,F401
from torchvic.coupling import CouplingError              # noqa: E402
from torchvic.groundwater import Grid, GroundwaterModel  # noqa: E402
import test_coupling_groundwater as T                    # noqa: E402

DEVICES = ['cpu'] + ([pytest.param('cuda', marks=pytest.mark.gpu)]
                     if torch.cuda.is_available() else [])
A = 100.0 * 100.0


def _volume(m, sy):
    """Sy storage above the bottom of the wet cells (m3), from the heads."""
    h, ib = m.h.cpu().numpy(), m.ibound.cpu().numpy()
    return float((sy * A * np.where(ib > 0, h - 0.0, 0.0)).sum())


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
@pytest.mark.parametrize('device', DEVICES)
def test_recharge_on_a_dry_cell_is_reported(device):
    # three cells in a row; the middle one starts below its bottom
    g = Grid.dis(1, 1, 3, 100.0, 100.0, 10.0, [0.0])
    strt = np.array([[[5.0, -1.0, 5.0]]])
    m = GroundwaterModel(g, k11=1.0, icelltype=1, sy=0.1, strt=strt,
                         device=device)
    m.set_recharge(1e-3)                       # m/d on every column
    for step in range(3):
        r = m.step(1.0)
        rates = r.rates()
        d = r.dry_report()
        # 1e-3 m/d over 100 m x 100 m = 10 m3/d per column
        assert rates['RCH'][0] == pytest.approx(20.0, rel=1e-12)
        assert d['recharge'] == pytest.approx(10.0, rel=1e-12)
        assert rates['RCH'][0] + d['recharge'] == pytest.approx(30.0,
                                                                rel=1e-12)
        assert d['cells'] == 1
        assert d['new'] == (1 if step == 0 else 0)
        assert d['storage'] == 0.0             # it never held water


@pytest.mark.parametrize('device', DEVICES)
def test_storage_of_a_cell_that_dries_is_reported(device):
    sy = 0.1
    g = Grid.dis(1, 3, 3, 100.0, 100.0, 10.0, [0.0])
    m = GroundwaterModel(g, k11=1e-3, icelltype=1, sy=sy, strt=1.0,
                         device=device)
    m.set_wells(([0], [1], [1]), [-2000.0])    # more than the cell holds
    s0 = _volume(m, sy)
    r = m.step(1.0)
    s1 = _volume(m, sy)
    rates = r.rates()
    d = r.dry_report()
    assert int(m.ibound[0, 1, 1]) == 0
    assert rates['WEL'] == (0.0, 0.0) and rates['STO-SY'] == (0.0, 0.0)
    # the cell held sy * A * 1 m = 1000 m3 and the budget has no term for it
    assert s1 - s0 == pytest.approx(-1000.0, rel=1e-12)
    assert d['storage'] == pytest.approx(1000.0, rel=1e-12)
    assert d['cells'] == 1 and d['new'] == 1
    ds_budget = -(rates['STO-SY'][0] - rates['STO-SY'][1]
                  + rates['STO-SS'][0] - rates['STO-SS'][1])
    assert s1 - s0 == pytest.approx(ds_budget - d['storage'], rel=1e-12)
    # the cell is counted once: the next step has nothing new to report
    d2 = m.step(1.0).dry_report()
    assert d2['cells'] == 1 and d2['new'] == 0 and d2['storage'] == 0.0


@pytest.mark.parametrize('device', DEVICES)
def test_no_dry_cell_no_report(device):
    g = Grid.dis(1, 3, 3, 100.0, 100.0, 10.0, [0.0])
    m = GroundwaterModel(g, k11=1e-3, icelltype=1, sy=0.1, strt=5.0,
                         device=device)
    m.set_recharge(1e-3)
    for _ in range(3):
        d = m.step(1.0).dry_report()
        assert d == dict(cells=0, new=0, recharge=0.0, storage=0.0)


# --------------------------------------------------------------------------
# the lumped connector
# --------------------------------------------------------------------------
def _thin_aquifer_run(days, device='cpu'):
    """20 cells, 2 m of aquifer, water table 1 m down, groundwater ET far
    above the recharge: every cell dries during the run."""
    gw = dict(aquifer=dict(k=1.0, sy=0.1, ss=0.0, thickness=2.0,
                           depth_to_water=1.0),
              drain=False, evt=dict(rate=2.0e-2, depth=10.0))
    m = T._run(days, device, gw=gw, src=dict(baseflow=0.5),
               ledger=dict(on_violation='reject'))
    m.initialize()
    c = T._gw(m)
    sy = c.model.sy[0].reshape(-1)[c._flat]

    def stored():
        h = c.model.h[0].reshape(-1)[c._flat]
        wet = c.model.ibound[0].reshape(-1)[c._flat] > 0
        return float((sy * c.area_d * torch.where(
            wet, h - c.bot, torch.zeros_like(h))).sum())
    s0 = stored()
    m.run()
    return m, c, stored() - s0


@pytest.mark.parametrize('device', DEVICES)
def test_connector_books_the_water_a_dry_cell_cannot_take(device):
    days = 40
    m, c, ds_heads = _thin_aquifer_run(days, device)
    assert int((c.model.ibound == 0).sum()) == T.N       # all dry at the end
    sent = 0.5 * days / 1000.0 * T.AREA * T.N
    t = m.ledger.totals('groundwater')
    # the recharge delivered is all booked as received, whether or not the
    # cells could take it; what they could not take is a named loss
    assert t['I_ext'] == pytest.approx(sent, rel=1e-12)
    rows = [r for r in m.ledger.balances if r['module'] == 'groundwater']
    drop = sum(r['detail_recharge_dropped'] for r in rows)
    dried = sum(r['detail_storage_dried'] for r in rows)
    assert drop > 0.0 and dried > 0.0
    assert t['E_other'] == pytest.approx(drop + dried, rel=1e-12)
    # dS is the storage change of the heads, the water of the cells that
    # dried included
    assert t['dS'] == pytest.approx(ds_heads, rel=1e-9)
    assert rows[-1]['detail_dry_cells'] == T.N
    # the step that dries a cell has terms the engine's own throughput does
    # not hold: the row's tolerance must still scale with them
    for r in rows:
        if r['E_other'] > 0.0:
            assert r['tolerance'] > 0.0
    # every row closes, the module's and the coupled domain's
    T._closes(m)
    assert abs(t['residual']) <= 1e-6 * sent


def test_connector_without_dry_cells_books_no_loss():
    gw = dict(aquifer=dict(k=1.0, sy=0.1, ss=0.0, thickness=50.0,
                           depth_to_water=3.0), drain=dict(cond=1.0e6))
    m = T._run(10, 'cpu', gw=gw, src=dict(baseflow=2.0),
               ledger=dict(on_violation='reject'))
    m.run()
    rows = [r for r in m.ledger.balances if r['module'] == 'groundwater']
    assert all(r['E_other'] == 0.0 for r in rows)
    assert all(r['detail_dry_cells'] == 0.0 for r in rows)
    assert all(r['detail_recharge_dropped'] == 0.0 for r in rows)
    assert all(r['detail_storage_dried'] == 0.0 for r in rows)


def test_head0_below_the_bottom_everywhere_is_refused():
    # the default depth to water (5 m) with 3 m of aquifer: no cell holds
    # water at the start
    gw = dict(aquifer=dict(k=1.0, sy=0.1, thickness=3.0, depth_to_water=5.0))
    m = T._run(2, 'cpu', gw=gw, src=dict(baseflow=1.0))
    with pytest.raises(CouplingError, match='head0|depth_to_water'):
        m.initialize()


def test_head0_below_the_bottom_in_some_cells_is_announced():
    dtw = np.full(T.N, 1.0)
    dtw[:3] = 6.0                      # three cells start below the bottom
    gw = dict(aquifer=dict(k=1.0, sy=0.1, thickness=3.0, depth_to_water=dtw))
    m = T._run(2, 'cpu', gw=gw, src=dict(baseflow=1.0))
    log = []
    m.runtime.log = lambda *a: log.append(' '.join(str(x) for x in a))
    m.initialize()
    said = [x for x in log if 'groundwater' in str(x) and 'dry' in str(x)]
    assert said and '3 of %d' % T.N in said[0]
