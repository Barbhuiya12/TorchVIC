"""The VIC-WUR connectors default to the corrected model (`fixed`), the
groundwater profile included, and a mode that is neither `exact` nor `fixed`
is refused instead of silently building the fixed model."""
import pytest

pytest.importorskip('torch')

from torchvic.coupling import CouplingError                              # noqa: E402
from torchvic.coupling.connectors import vicwur_setup                    # noqa: E402


def test_groundwater_profile_defaults_to_fixed():
    import inspect
    from torchvic.coupling.connectors.groundwater import (
        VicWur3GroundwaterConnector)
    sig = inspect.signature(VicWur3GroundwaterConnector.__init__)
    assert sig.parameters['mode'].default == 'fixed'


@pytest.mark.parametrize('mode', ['Exact', 'exact ', 'FIXED', '', None])
def test_modules_refuses_a_mode_it_does_not_know(mode):
    with pytest.raises(CouplingError, match="'exact' or 'fixed'"):
        vicwur_setup.modules('global.txt', None, mode=mode)
