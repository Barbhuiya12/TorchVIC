"""The groundwater connector says which fields are placeholders, field by
field, and refuses option keys it does not read (a misspelt name must not
leave its field at the placeholder without a word)."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import CouplingError, TorchVIC               # noqa: E402
from test_coupling_groundwater import Source, _domain, _gw          # noqa: E402


def _model(msgs, **gw):
    return TorchVIC.from_dict(
        dict(run=dict(device='cpu', log=False, duration_days=1),
             modules=dict(src=dict(connector='two_store'),
                          groundwater=dict(connector='groundwater',
                                           domain=_domain(), **gw)),
             connections=[{'from': 'src.baseflow',
                           'to': 'groundwater.recharge'}]),
        connectors=dict(src=Source()), log=msgs.append)


def test_partial_aquifer_names_every_placeholder():
    msgs = []
    m = _model(msgs, aquifer=dict(k=5.0)).initialize()
    c = _gw(m)
    text = ' '.join(str(x) for x in msgs)
    assert 'placeholder' in text
    for name in ('sy=', 'ss=', 'thickness=', 'top=', 'depth_to_water=',
                 'drain depth=', 'drain conductance='):
        assert name in text, name
    assert not c.synthetic and 'k=' not in c.placeholders[0]


def test_fully_given_aquifer_and_drains_say_nothing():
    msgs = []
    m = _model(msgs, aquifer=dict(k=5.0, sy=0.1, ss=1e-5, thickness=50.0,
                                  top=0.0, depth_to_water=5.0),
               drain=dict(depth=2.0, cond=1e4)).initialize()
    assert _gw(m).placeholders == []
    assert not any('placeholder' in str(x) or 'SYNTHETIC' in str(x)
                   for x in msgs)


@pytest.mark.parametrize('opt,bad', [
    ('aquifer', dict(k=5.0, specific_yield=0.2)),
    ('drain', dict(depth=2.0, conductance=1e4)),
    ('river', dict(cond=1e4, stag=1.0)),
    ('evt', dict(rate=1e-3, extinction=2.0))])
def test_unknown_option_keys_are_refused(opt, bad):
    with pytest.raises(CouplingError, match='unknown key'):
        _model([], **{opt: bad})


def _text(msgs):
    return ' '.join(str(x) for x in msgs)


def test_river_and_evt_placeholders_are_named():
    msgs = []
    m = _model(msgs, aquifer=dict(k=5.0), river=dict(cond=1e4),
               evt=dict(rate=1e-3)).initialize()
    text = _text(msgs)
    for name in ('river stage=top - 1 m', 'river bottom=stage - 1 m',
                 'evt surface=top', 'evt extinction depth=2 m'):
        assert name in text, name
    assert any('river stage' in p for p in _gw(m).placeholders)
    # a given bed thickness is named as the thickness used, not as invented
    msgs = []
    _model(msgs, aquifer=dict(k=5.0),
           river=dict(cond=1e4, bed_thickness=0.5)).initialize()
    assert 'river bottom=stage - 0.5 m' in _text(msgs)
    assert 'no bed_thickness' not in _text(msgs)


def test_given_river_and_evt_values_are_not_placeholders():
    msgs = []
    m = _model(msgs, aquifer=dict(k=5.0, sy=0.1, ss=1e-5, thickness=50.0,
                                  top=0.0, depth_to_water=5.0),
               drain=dict(depth=2.0, cond=1e4),
               river=dict(cond=1e4, stage=-1.0, bottom=-2.0),
               evt=dict(rate=1e-3, surface=0.0, depth=3.0)).initialize()
    assert _gw(m).placeholders == []
    assert 'placeholder' not in _text(msgs)


def test_null_values_are_not_given_values():
    """`k: null` (YAML `k:`) is absent: it takes the placeholder, and says so."""
    msgs = []
    c = _gw(_model(msgs, aquifer=dict(k=None, sy=None,
                                      thickness=None)).initialize())
    assert c.synthetic and 'SYNTHETIC' in _text(msgs)
    msgs = []
    c = _gw(_model(msgs, aquifer=dict(k=5.0, sy=None, depth_to_water=None),
                   drain=dict(depth=None, cond=None),
                   river=dict(cond=1e4, stage=None, bottom=None),
                   evt=dict(rate=1e-3, surface=None, depth=None)
                   ).initialize())
    text = ' '.join(c.placeholders)
    for name in ('sy=', 'depth_to_water=', 'drain depth=',
                 'drain conductance=', 'river stage', 'river bottom',
                 'evt surface', 'evt extinction depth'):
        assert name in text, name
    assert not c.synthetic


def test_head0_replaces_depth_to_water():
    msgs = []
    c = _gw(_model(msgs, aquifer=dict(k=5.0, sy=0.1, ss=1e-5, thickness=50.0,
                                      top=0.0, head0=-3.0)).initialize())
    assert not any('depth_to_water' in p for p in c.placeholders)
    msgs = []
    c = _gw(_model(msgs, aquifer=dict(k=5.0, sy=0.1, ss=1e-5, thickness=50.0,
                                      top=0.0)).initialize())
    assert any('depth_to_water' in p for p in c.placeholders)


def test_every_allowed_key_is_accepted_and_read():
    import inspect
    from torchvic.coupling.connectors import groundwater as G
    from torchvic.coupling import registry
    lists = dict(aquifer=G.AQUIFER_KEYS, drain=G.DRAIN_KEYS,
                 river=G.RIVER_KEYS, evt=G.EVT_KEYS)
    src = inspect.getsource(G.GroundwaterConnector.initialize)
    for opt, keys in lists.items():
        registry.get('groundwater').make(**{opt: {k: 1.0 for k in keys}})
        for k in keys:
            assert "'%s'" % k in src, (opt, k)       # the code reads it
