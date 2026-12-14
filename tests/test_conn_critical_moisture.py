"""The critical moisture of the irrigation demand comes from the parameter
file's Wcr_FRACT; a table that is there but unreadable is an error, and the
placeholder (0.35 of max_moist) is said when nothing else exists.

The first three tests call `common.critical_from_params`; the rest run
`WaterUseConnector.initialize` on a stub driver (no sample data), so the
order of the sources (`wcr_fract`, the parameter table, `w_crit_mm`, the
placeholder) and what the connector says are checked in every run."""
import datetime
import types

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import CouplingError                          # noqa: E402
from torchvic.coupling.connector import Context                      # noqa: E402
from torchvic.coupling.connectors import common                      # noqa: E402
from torchvic.coupling.connectors.wateruse import WaterUseConnector  # noqa: E402

D = torch.float64


class _Par:
    def __init__(self, wcr=None, exc=None):
        self.wcr, self.exc = wcr, exc

    def critical_moisture(self):
        if self.exc is not None:
            raise self.exc
        return (self.wcr,)


def _mx():
    return torch.full((3, 2), 100.0, dtype=D)


def test_values_come_from_the_table():
    drv = types.SimpleNamespace(par=_Par(np.full((3, 2), 40.0)))
    got = common.critical_from_params(drv, 'cpu', D, _mx(), None)
    assert torch.equal(got, torch.full((3, 2), 40.0, dtype=D))
    drv = types.SimpleNamespace(case=types.SimpleNamespace(
        par=_Par(np.full((2, 3), 30.0))))              # [layer, cell]
    assert common.critical_from_params(drv, 'cpu', D, _mx(), None).shape \
        == (3, 2)


def test_no_table_gives_the_default():
    drv = types.SimpleNamespace()
    assert common.critical_from_params(drv, 'cpu', D, _mx(), 'dflt') == 'dflt'
    drv = types.SimpleNamespace(case=types.SimpleNamespace())
    assert common.critical_from_params(drv, 'cpu', D, _mx(), None) is None


def test_a_table_that_fails_to_read_is_not_replaced_by_the_default():
    drv = types.SimpleNamespace(par=_Par(exc=ValueError('bad Wcr_FRACT')))
    with pytest.raises(ValueError, match='bad Wcr_FRACT'):
        common.critical_from_params(drv, 'cpu', D, _mx(), 'dflt')
    drv = types.SimpleNamespace(par=_Par(np.full((5, 5), 1.0)))
    with pytest.raises(CouplingError, match='shape'):
        common.critical_from_params(drv, 'cpu', D, _mx(), 'dflt')


# -- WaterUseConnector.initialize: which source, and what is said -----------
class _Driver:
    """What `initialize` reads of a VIC driver: three cells, two layers, one
    tile. `par` is the parameter table of a streamed case, `case_par` that of
    a loaded case, `w_crit` the soil's `w_crit_mm`."""
    n_cells = 3
    steps_per_day = 1
    frac = None
    dates = [datetime.datetime(2000, 1, 1)]

    def __init__(self, par=None, case_par=None, w_crit=None):
        self.par = par
        self.case = types.SimpleNamespace(par=case_par)
        self.area = torch.full((3,), 1.0e6, dtype=D)
        self._soil = types.SimpleNamespace(max_moist=_mx(), w_crit_mm=w_crit)

    def soil(self):
        return self._soil

    def mosaic(self):
        return types.SimpleNamespace(
            cv=torch.ones(3, 1, dtype=D), root_frac=torch.ones(3, 1, 2, dtype=D))


def _init(drv, **opt):
    """Initialise the connector on `drv`; return it and what it said. The
    three source stores are sized, so the connector does not say that a
    source is unlimited and what it says is about the critical moisture."""
    said = []
    ctx = Context(device='cpu', dtype=D, log=lambda *a: said.append(
        ' '.join(str(x) for x in a)))
    stores = dict(river_store_m3=1.0e9, gw_store_m3=1.0e9,
                  res_store_m3=1.0e9)
    irr = WaterUseConnector(driver=drv, irrigated_fraction=1.0,
                            **dict(stores, **opt))
    irr.initialize(ctx)
    return irr, said


def test_the_placeholder_is_said_once_when_nothing_else_exists():
    irr, said = _init(_Driver())
    assert torch.allclose(irr.wcr, 0.35 * _mx(), rtol=1e-12, atol=0)
    assert len(said) == 1 and 'PLACEHOLDER' in said[0]
    assert 'wcr_fract' in said[0]                      # says what to give
    assert torch.allclose(irr.wfc, irr.wcr / 0.7, rtol=1e-12, atol=0)


@pytest.mark.parametrize('where', ['par', 'case_par'])
def test_the_parameter_table_beats_w_crit_mm_and_says_nothing(where):
    drv = _Driver(w_crit=torch.full((3, 2), 25.0, dtype=D),
                  **{where: _Par(np.full((3, 2), 40.0))})
    irr, said = _init(drv)
    assert torch.equal(irr.wcr, torch.full((3, 2), 40.0, dtype=D))
    assert said == []


def test_w_crit_mm_is_used_without_a_table_and_says_nothing():
    drv = _Driver(w_crit=torch.full((3, 2), 25.0, dtype=D))
    irr, said = _init(drv)
    assert torch.equal(irr.wcr, torch.full((3, 2), 25.0, dtype=D))
    assert said == []


@pytest.mark.parametrize('others', [False, True])
def test_wcr_fract_skips_every_other_source_and_says_nothing(others):
    # with every other source present, the table is not even read (it would
    # raise); with none, the placeholder is not said
    drv = _Driver(par=_Par(exc=ValueError('not read')),
                  w_crit=torch.full((3, 2), 25.0, dtype=D)) if others \
        else _Driver()
    irr, said = _init(drv, wcr_fract=0.5)
    assert torch.allclose(irr.wcr, 0.5 * _mx(), rtol=1e-12, atol=0)
    assert said == []


def test_initialize_stops_on_a_table_that_fails_to_read():
    w = torch.full((3, 2), 25.0, dtype=D)             # not a way out
    with pytest.raises(ValueError, match='bad Wcr_FRACT'):
        _init(_Driver(par=_Par(exc=ValueError('bad Wcr_FRACT')), w_crit=w))
    with pytest.raises(CouplingError, match='shape'):
        _init(_Driver(par=_Par(np.full((5, 5), 1.0)), w_crit=w))
