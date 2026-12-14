"""A VIC whose phase_group is a name takes the group its own runtime's
VIC-WUR connectors joined, not the latest group of that name."""
import types
import weakref

import pytest

pytest.importorskip('torch')

from torchvic.coupling import registry                              # noqa: E402
from torchvic.coupling.connector import Connector                   # noqa: E402
from torchvic.coupling.connectors import vicwur_common as vc         # noqa: E402
from torchvic.coupling.runtime import Runtime                       # noqa: E402
from torchvic.coupling.spec import CouplingError                    # noqa: E402
from torchvic.coupling import schema                                # noqa: E402


def _runtime():
    g = vc.WurGroup('vicwur')
    members = {'vicwur_a': types.SimpleNamespace(group=g, phase_group=None),
               'vic': types.SimpleNamespace(phase_group='vicwur')}
    return g, members


def test_two_runtimes_built_before_either_is_initialised_keep_their_groups(
        monkeypatch):
    ga, ma = _runtime()
    gb, mb = _runtime()
    monkeypatch.setitem(vc._GROUPS, 'vicwur', weakref.ref(gb))  # the latest
    vc.bind_phase_groups(ma)
    vc.bind_phase_groups(mb)
    assert ma['vic'].phase_group is ga
    assert mb['vic'].phase_group is gb


def test_a_name_without_members_is_left_for_get_group():
    c = {'vic': types.SimpleNamespace(phase_group='elsewhere'),
         'x': types.SimpleNamespace(group=vc.WurGroup('vicwur'))}
    vc.bind_phase_groups(c)
    assert c['vic'].phase_group == 'elsewhere'


def test_a_group_object_is_kept():
    g = vc.WurGroup('vicwur')
    c = {'vic': types.SimpleNamespace(phase_group=g)}
    vc.bind_phase_groups(c)
    assert c['vic'].phase_group is g


class _PhaseVic(Connector):
    """The VIC side of the binding only: a connector with a phase_group and
    no data (the real one needs a global parameter file)."""
    name = 'vic_phase_stub'
    version = '1'

    def __init__(self, phase_group=None, **config):
        super().__init__(**config)
        self.phase_group = phase_group


class _Member(vc.WurConnector):
    """A VIC-WUR member that joins its group at construction like the real
    ones, without their input data."""
    name = 'member_stub'
    version = '1'
    kind = 'routing'
    role = 'routing'


@pytest.fixture
def stub_vic():
    registry.register('vic_phase_stub', lambda **c: _PhaseVic(**c))
    registry.register('member_stub', lambda **c: _Member(**c))
    yield
    registry.unregister('vic_phase_stub')
    registry.unregister('member_stub')


def _build(nroutes=1):
    mods = {'vic': dict(connector='vic_phase_stub', phase_group='vicwur')}
    for i in range(nroutes):
        mods['route%d' % i] = dict(connector='member_stub',
                                   group='vicwur')
    cfg = schema.from_dict(dict(run=dict(device='cpu', log=False),
                                modules=mods, connections=[]))
    return Runtime(cfg)


def test_runtime_build_binds_each_vic_to_its_own_runtime_group(
        stub_vic, monkeypatch):
    monkeypatch.setattr(vc, '_GROUPS', {})
    a = _build()
    b = _build()          # built before a is initialised
    ga, gb = a.connectors['route0'].group, b.connectors['route0'].group
    assert ga is not gb
    assert a.connectors['vic'].phase_group is ga
    assert b.connectors['vic'].phase_group is gb


def test_two_groups_of_one_name_in_a_runtime_are_refused(
        stub_vic, monkeypatch):
    monkeypatch.setattr(vc, '_GROUPS', {})
    # two routing members join one group of the name (a role clash opens a
    # second group): the name does not say which one the VIC belongs to
    with pytest.raises(CouplingError, match='more than one group'):
        _build(nroutes=2)
