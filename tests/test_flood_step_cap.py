"""The flood sub-step is min(max_dt, cfl dx / sqrt(g h_max)): the cap, not the
CFL condition, is the step in shallow water, and docs/connectors/flood.md says
so (the depth below which the cap binds, its default, and the option)."""
import inspect
import math
import os
import re

import numpy as np
import pytest

import _paths  # noqa: F401

torch = pytest.importorskip('torch')

from torchvic.flood import FloodEngine                         # noqa: E402
from torchvic.flood.engine import G                            # noqa: E402

DOC = os.path.join(_paths.REPO, 'docs', 'connectors', 'flood.md')
CFL, MAX_DT = 0.7, 10.0


def h_cap(dx, cfl=CFL, max_dt=MAX_DT):
    """Deepest water for which the cap is still the step."""
    return (cfl * dx / max_dt) ** 2 / G


def _ledger(dx, h0, T):
    z = np.zeros((6, 6))
    e = FloodEngine(z, dx, 0.03, device='cpu', backend='torch')
    e.h.fill_(h0)
    return e.run(T, runoff=np.zeros(z.shape))['ledger']


def test_cap_depths_of_the_documented_grids():
    assert round(h_cap(100.0), 3) == 4.997
    assert round(h_cap(1000.0), 1) == 499.7


@pytest.mark.parametrize('dx', [100.0, 1000.0])
def test_step_is_the_cap_in_water_shallower_than_the_cap_depth(dx):
    T = 200.0
    L = _ledger(dx, 0.99 * h_cap(dx), T)
    assert L['dt_max'] == MAX_DT
    assert L['dt_min'] == MAX_DT
    assert L['dt_cfl_min'] == MAX_DT
    assert L['steps'] == int(T / MAX_DT)


@pytest.mark.parametrize('dx', [100.0, 1000.0])
def test_step_is_the_cfl_step_in_water_deeper_than_the_cap_depth(dx):
    h0 = 1.2 * h_cap(dx)
    L = _ledger(dx, h0, 200.0)
    cfl_dt = CFL * dx / math.sqrt(G * h0)
    assert cfl_dt < MAX_DT
    assert L['dt_max'] == pytest.approx(cfl_dt, rel=1e-12)
    assert L['dt_cfl_min'] == pytest.approx(cfl_dt, rel=1e-12)
    assert L['steps'] > int(200.0 / MAX_DT)


def test_a_day_at_100_m_in_shallow_water_is_8640_steps():
    L = _ledger(100.0, 0.5, 86400.0)
    assert L['steps'] == 8640
    assert L['dt_max'] == MAX_DT


def _doc():
    with open(DOC, encoding='utf-8') as f:
        return f.read()


def test_docs_name_the_step_cap_and_its_default():
    """`max_dt` is a connector option with the engine's default; the docs
    list it with that default."""
    from torchvic.coupling.connectors.flood import FloodConnector
    default = inspect.signature(FloodConnector.__init__).parameters[
        'max_dt'].default
    assert default == MAX_DT
    text = _doc()
    assert re.search(r'\|\s*`max_dt` \(default %g\)' % default, text)


def test_docs_state_the_depth_below_which_the_cap_is_the_step():
    text = _doc()
    assert '%.3f m at dx = 100 m' % h_cap(100.0) in text
    assert '%.1f m at dx = 1 km' % h_cap(1000.0) in text
    assert '%d steps' % round(86400.0 / MAX_DT) in text


def test_docs_do_not_say_the_step_is_set_by_the_deepest_water_alone():
    text = _doc()
    assert 'set by the deepest water on the grid' not in text
