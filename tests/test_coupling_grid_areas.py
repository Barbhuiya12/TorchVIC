"""One grid name, one set of areas: two connectors that declare the same
grid with different cell areas book the same depth as different volumes."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import CouplingError, TorchVIC     # noqa: E402


def _model(area_up, area_down):
    return TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=3),
        modules=dict(up=dict(connector='two_store', n=4, grid='g',
                             area_m2=area_up),
                     down=dict(connector='two_store', n=4, grid='g',
                               area_m2=area_down, precip=0.5)),
        connections=[{'from': 'up.outflow', 'to': 'down.inflow'}]))


def test_different_areas_for_one_grid_are_refused():
    with pytest.raises(CouplingError, match="grid 'g' has different areas"):
        _model(1.0e6, 2.0e6).initialize()


@pytest.mark.parametrize('b', [1.0e6, 1.0e6 * (1 + 1e-9),
                               # the size of a float32 rounding of an area
                               1.0e6 * (1 + 6e-8)])
def test_equal_areas_up_to_rounding_run(b):
    m = _model(1.0e6, b).initialize()
    m.run()
    assert all(r['ok'] for r in m.ledger.coupled)
