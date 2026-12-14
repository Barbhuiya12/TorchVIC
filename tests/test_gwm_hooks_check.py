"""wpwp_floor and vcs_drain are wired on the VIC runoff only: a group that
sets them through core_hooks together with the GWM member is refused, as the
VicwurCore constructor refuses them."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import _paths  # noqa: E402,F401
from torchvic.coupling.connectors.vicwur_common import WurGroup  # noqa: E402
from torchvic.vicwur.core import VicwurCore  # noqa: E402


class _Gwm:
    def core_hooks(self, core):
        core.gwm = 'exact'


class _Floor:
    def core_hooks(self, core):
        core.wpwp_floor = torch.ones(2, dtype=torch.bool)


class _Drain:
    def core_hooks(self, core):
        core.vcs_drain = {}


class _Group:
    vic = None
    vic_core = WurGroup.vic_core

    def __init__(self, *members):
        self.roles = {i: m for i, m in enumerate(members)}


@pytest.mark.parametrize('hook', [_Floor, _Drain])
@pytest.mark.parametrize('order', [0, 1])
def test_hook_with_gwm_is_refused(hook, order):
    m = [_Gwm(), hook()]
    if order:
        m.reverse()
    with pytest.raises(ValueError, match='not gwm'):
        _Group(*m).vic_core()


def test_hook_without_gwm_is_kept():
    core = _Group(_Floor()).vic_core()
    assert core.wpwp_floor is not None
    assert VicwurCore(gwm='exact').gwm == 'exact'
