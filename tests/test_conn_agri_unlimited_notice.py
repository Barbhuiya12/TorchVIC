"""A source of the irrigation connector without a store size is unlimited
(1e30 m3) and not wired to the routing, reservoir and groundwater
connectors: the run says so, naming the sources and the options to set.
With `groundwater: true` the groundwater share is also requested of the
wells, but the engine still allocates it from the connector's groundwater
store: unset that store is unlimited too (the aquifer does not cap the
share), and a `gw_store_m3` given caps the share asked of the wells."""
import os

import pytest

torch = pytest.importorskip('torch')

from test_conn_agri import IRR, LINKS, _driver, _env, STEHE         # noqa: E402,F401
from test_combos_glue import LINKS as GW_LINKS                      # noqa: E402
from torchvic import case as _case                                  # noqa: E402
from torchvic.coupling import TorchVIC                              # noqa: E402
from torchvic.coupling.connectors.wateruse import WaterUseConnector  # noqa: E402
from torchvic.coupling.vic import VicConnector                      # noqa: E402


def _init(msgs, **irr):
    drv = _driver('cpu')
    conns = dict(vic=VicConnector(driver=drv, exchange='day',
                                  soil_add_mode='cap'),
                 irrigation=WaterUseConnector(driver=drv, **dict(IRR, **irr)))
    m = TorchVIC.from_dict(
        dict(run=dict(device='cpu', log=False),
             modules=dict(vic=dict(connector='vic', global_param=STEHE),
                          irrigation=dict(connector='irrigation')),
             connections=list(LINKS)), connectors=conns, log=msgs.append)
    with torch.inference_mode():
        m.initialize()
    return m.connector('irrigation')


def _model_gw(msgs, **irr):
    """VIC + irrigation (groundwater: true) + groundwater, as in
    tests/test_combos_glue.py, initialised."""
    from torchvic.coupling.vic import CaseDriver
    c = _case.load(STEHE, device='cpu', log=lambda *a: None)
    drv = CaseDriver(c)
    opts = dict(wcr_fract=0.95, wfc_fract=1.0, irrigated_fraction=0.5,
                gw_fraction=1.0, groundwater=True)
    conns = dict(vic=VicConnector(driver=drv, exchange='day',
                                  soil_add_mode='cap'),
                 irrigation=WaterUseConnector(driver=drv, **dict(opts, **irr)))
    mods = dict(vic=dict(connector='vic', global_param=STEHE),
                irrigation=dict(connector='irrigation'),
                groundwater=dict(connector='groundwater', domain=c.dom,
                                 interval_days=1.0,
                                 aquifer=dict(k=2.0, sy=0.1, ss=0.0,
                                              thickness=60.0,
                                              depth_to_water=4.0),
                                 drain=dict(cond=5.0e4)))
    m = TorchVIC.from_dict(
        dict(run=dict(device='cpu', log=False), modules=mods,
             connections=list(GW_LINKS)), connectors=conns, log=msgs.append)
    with torch.inference_mode():
        m.initialize()
    return m


def _init_gw(msgs, **irr):
    return _model_gw(msgs, **irr).connector('irrigation')


def test_default_sources_are_named_unlimited():
    msgs = []
    c = _init(msgs)
    text = ' '.join(str(x) for x in msgs)
    assert 'UNLIMITED' in text
    for k in ('river_store_m3', 'gw_store_m3', 'res_store_m3'):
        assert k in text
    assert c.unlimited == ['river', 'groundwater', 'reservoir']
    assert ('not wired to the routing, groundwater and reservoir connectors'
            in text)
    assert 'wells' not in text


def test_only_the_sources_left_unset_are_named():
    msgs = []
    c = _init(msgs, river_store_m3=2.0e6, gw_store_m3=5.0e5)
    text = ' '.join(str(x) for x in msgs)
    assert c.unlimited == ['reservoir']
    assert 'res_store_m3' in text and 'river_store_m3' not in text


def test_no_notice_when_every_store_is_sized():
    msgs = []
    c = _init(msgs, river_store_m3=2.0e6, gw_store_m3=5.0e5,
              res_store_m3=5.0e5)
    assert c.unlimited == []
    assert not any('UNLIMITED' in str(x) for x in msgs)


def test_with_wells_the_unset_groundwater_store_is_still_named_unlimited():
    msgs = []
    c = _init_gw(msgs)
    text = ' '.join(str(x) for x in msgs)
    assert c.unlimited == ['river', 'groundwater', 'reservoir']
    assert 'UNLIMITED source(s) river, groundwater, reservoir' in text
    assert ('no river_store_m3, gw_store_m3, res_store_m3 given, 1e30 m3'
            in text)
    # the share is also requested of the wells; the aquifer does not cap it
    # and neither does the 1e30 m3 store
    for w in ('also requested of the wells', 'groundwater.pumping_request',
              'The aquifer does not cap the share', 'payable store',
              'does not reduce soil_add',
              "the connector's groundwater store, 1e30 m3, is the only cap "
              'on the share'):
        assert w in text
    assert text.count('UNLIMITED') == 1


def test_with_wells_a_gw_store_m3_given_is_not_unlimited_and_caps_the_share():
    msgs = []
    c = _init_gw(msgs, gw_store_m3=5.0e5)
    text = ' '.join(str(x) for x in msgs)
    assert c.unlimited == ['river', 'reservoir']
    assert 'UNLIMITED source(s) river, reservoir' in text
    assert 'no river_store_m3, res_store_m3 given' in text
    assert 'gw_store_m3 caps the share' in text
    assert 'The aquifer does not cap the share' in text
    assert '1e30' in text and "connector's groundwater store" not in text


def test_no_notice_with_wells_and_every_store_sized():
    msgs = []
    c = _init_gw(msgs, river_store_m3=2.0e6, gw_store_m3=5.0e5,
                 res_store_m3=5.0e5)
    assert c.unlimited == []
    assert not any('UNLIMITED' in str(x) for x in msgs)


def _total(m, source, quantity, leg='sent'):
    return sum(x['amount'] for x in m.ledger.transfers
               if x['source'] == source and x['quantity'] == quantity
               and x['leg'] == leg)


def test_with_wells_the_share_is_capped_by_gw_store_m3_not_by_the_aquifer():
    """What the notice and the documentation say, run over 8 days with
    `groundwater: true`: unset, the engine's groundwater store stays at
    1e30 m3 and the wells are asked for the whole share; with a store of
    1 m3 per cell the store ends empty and the wells are asked for no more
    than it held, while the soil receives the same water (the shortfall is
    taken from the reservoir and river sources)."""
    runs = {}
    for name, kw in (('unset', {}), ('sized', dict(gw_store_m3=1.0))):
        msgs = []
        with torch.inference_mode():
            m = _model_gw(msgs, **kw)
            m.run(until=8 * 86400.0)
        c = m.connector('irrigation')
        led = c.engine.led
        runs[name] = dict(
            store=c.gw.clone(), n=c.gw.numel(),
            asked=_total(m, 'groundwater', 'pumping'),
            from_gw=float(led['wd_gw'].sum()),
            from_surface=float((led['wd_res'] + led['wd_riv']).sum()),
            soil_add=_total(m, 'irrigation', 'soil_add'))
    u, z = runs['unset'], runs['sized']
    # unset: nothing is taken from the aquifer's cap, the store is untouched
    assert torch.equal(u['store'], torch.full_like(u['store'], 1.0e30))
    assert u['from_gw'] > 1.0e3 * u['n']
    assert u['from_surface'] == 0.0
    assert u['asked'] == pytest.approx(u['from_gw'], rel=1e-9)
    # sized: the store caps and is depleted by the share asked of the wells
    assert torch.equal(z['store'], torch.zeros_like(z['store']))
    assert z['from_gw'] == pytest.approx(1.0 * z['n'], rel=1e-9)
    assert z['asked'] == pytest.approx(z['from_gw'], rel=1e-9)
    assert z['from_surface'] == pytest.approx(u['from_gw'] - z['from_gw'],
                                              rel=1e-9)
    # the water the soil receives does not change
    assert z['soil_add'] == pytest.approx(u['soil_add'], rel=1e-9)


def test_the_log_points_to_docs_that_say_what_it_claims():
    msgs = []
    _init(msgs)
    text = ' '.join(str(x) for x in msgs)
    assert 'docs/connectors/irrigation.md' in text
    assert 'booked in Q_out and do not enter the routing connector' in text
    doc = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                       'docs', 'connectors', 'irrigation.md')
    if not os.path.exists(doc):
        pytest.skip('the documentation is not shipped with the tests')
    with open(doc, encoding='utf-8') as fh:
        words = ' '.join(fh.read().split())
    assert 'booked in `Q_out` and do not enter the routing connector' in words
    assert "no output to the routing connector's `withdrawal_request`" in words
    # the groundwater paragraph says what the code does with wells
    for w in ('is also requested of the [groundwater connector]',
              'The share is not capped by the aquifer',
              'A `gw_store_m3` that is given still caps the share',
              'Left unset, the store is 1e30 m3 and caps nothing',
              'groundwater among the unlimited sources'):
        assert w in words, w
