"""A module's declared Q_out / I_ext must cover what it sent / received.

The coupled row replaces each connection's water by the measured volume of
the export (leg 'sent') and of the mapped input (leg 'delivered'):

    R_c = sum_m R_m + sent - delivered - dS_buffers

That cancels only if sent equals the Q_out the sender booked and delivered
equals the I_ext the receiver booked.  A connector that exports more than it
declared (a wrong area, an export rescaled after the balance was built) makes
water through the connection and R_c stays zero, so each module's sent and
received amounts are held to its own declared terms.
"""
import dataclasses

import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import StepRejected, TorchVIC, registry   # noqa: E402
from torchvic.coupling.connector import Balance                   # noqa: E402
from torchvic.coupling.ledger import Ledger                       # noqa: E402
from torchvic.coupling.toy import TwoStoreConnector               # noqa: E402


class Doubler(TwoStoreConnector):
    """Declares Q_out = k_out B in its balance, exports twice that."""

    def compute(self, inputs, context, dt):
        p = super().compute(inputs, context, dt)
        p.exports['outflow'] = 2.0 * p.exports['outflow']
        return p


registry.register('doubler_r004', lambda **k: Doubler(**k), 'test',
                  replace=True)


def _cfg(up):
    return dict(run=dict(device='cpu', log=False, duration_days=6),
                modules=dict(up=dict(connector=up, n=4, grid='g'),
                             down=dict(connector='two_store', n=4, grid='g',
                                       precip=0.5)),
                connections=[{'from': 'up.outflow', 'to': 'down.inflow'}])


def test_conservative_pair_still_runs():
    m = TorchVIC.from_dict(_cfg('two_store')).initialize()
    m.run()
    assert all(r['ok'] for r in m.ledger.coupled)


def test_export_larger_than_declared_outflow_is_rejected():
    m = TorchVIC.from_dict(_cfg('doubler_r004')).initialize()
    with pytest.raises(StepRejected) as e:
        m.run()
    assert 'up' in str(e.value) and 'Q_out' in str(e.value)


def _leg(src, dst, leg, amount):
    t = Ledger.transfer(src, dst, 'x', amount, 'm3', 'g', 0.0, 86400.0)
    t['leg'] = leg
    return t


def _rows(led, bals):
    rows = []
    for name, b in bals.items():
        row, pr = led.check_module(name, 0.0, 86400.0, b)
        assert not pr, pr
        rows.append(row)
    return rows


def test_sent_more_than_q_out_is_a_violation():
    led = Ledger()
    up = Balance(Q_out=10.0, dS=-10.0, scale=40.0)
    down = Balance(I_ext=20.0, dS=20.0, scale=40.0)
    tr = [_leg('up', 'down', 'sent', 20.0), _leg('up', 'down', 'delivered', 20.0)]
    row, pr = led.check_coupled(0.0, 86400.0, _rows(led, dict(up=up, down=down)),
                                tr, 0.0)
    assert not row['ok'] and any('up' in x and 'Q_out' in x for x in pr)


def test_delivered_more_than_i_ext_is_a_violation():
    led = Ledger()
    up = Balance(Q_out=20.0, dS=-20.0, scale=40.0)
    down = Balance(I_ext=10.0, dS=10.0, scale=40.0)
    tr = [_leg('up', 'down', 'sent', 20.0), _leg('up', 'down', 'delivered', 20.0)]
    row, pr = led.check_coupled(0.0, 86400.0, _rows(led, dict(up=up, down=down)),
                                tr, 0.0)
    assert not row['ok'] and any('down' in x and 'I_ext' in x for x in pr)


def test_declared_exchanges_that_match_pass():
    led = Ledger()
    up = Balance(Q_out=20.0, dS=-20.0, scale=40.0)
    down = Balance(I_ext=20.0, dS=20.0, scale=40.0)
    tr = [_leg('up', 'down', 'sent', 20.0), _leg('up', 'down', 'delivered', 20.0)]
    row, pr = led.check_coupled(0.0, 86400.0, _rows(led, dict(up=up, down=down)),
                                tr, 0.0)
    assert row['ok'] and not pr


def test_consumed_water_applied_again_cannot_exceed_what_was_consumed():
    led = Ledger()
    wu = Balance(I_ext=10.0, Q_out=4.0, E_other=6.0, scale=30.0)
    irr = Balance(I_ext=9.0, Q_out=9.0, X_in_E=9.0, scale=30.0)
    row, pr = led.check_coupled(0.0, 86400.0,
                                _rows(led, dict(wu=wu, irr=irr)), [], 0.0)
    assert not row['ok'] and any('X_in_E' in x for x in pr)
    assert row['E_boundary'] == pytest.approx(-3.0)
    irr = Balance(I_ext=6.0, Q_out=6.0, X_in_E=6.0, scale=30.0)
    row, pr = led.check_coupled(0.0, 86400.0,
                                _rows(led, dict(wu=wu, irr=irr)), [], 0.0)
    assert row['ok'] and not pr


def test_duplicate_larger_than_the_inflow_is_a_violation():
    led = Ledger()
    dams = Balance(I_ext=2.0, Q_out=2.0, X_dup=5.0, scale=20.0)
    row, pr = led.check_coupled(0.0, 86400.0,
                                _rows(led, dict(dams=dams)), [], 0.0)
    assert not row['ok'] and any('dams' in x and 'I_ext' in x for x in pr)
    assert row['I_boundary'] == pytest.approx(-3.0)


def test_a_tenth_of_a_percent_is_seen_on_a_domain_size_run():
    """The module's own tolerance grows with the number of terms and the
    storage totals (VIC: n_terms ~ 2e9 on a domain of 3e5 cells); the
    allowance for comparing what it sent with what it booked uses the water
    compared only, so a 0.1 % export error is found where the module's
    tolerance (here 1.5e4 m3 of 1e7) could not."""
    led = Ledger()
    nt = (8 * 744 + 8) * 291273
    up = Balance(Q_out=1.0e7, dS=-1.0e7, n_terms=nt, scale=1.0e10)
    down = Balance(I_ext=1.001e7, dS=1.001e7, n_terms=nt, scale=1.0e10)
    rows = _rows(led, dict(up=up, down=down))
    assert rows[0]['tolerance'] > 1.0e4              # the loose module bound
    tr = [_leg('up', 'down', 'sent', 1.001e7),
          _leg('up', 'down', 'delivered', 1.001e7)]
    row, pr = led.check_coupled(0.0, 86400.0, rows, tr, 0.0)
    assert abs(row['residual']) <= row['tolerance']   # R_c cannot see it
    assert not row['ok'] and any('up' in x and 'Q_out' in x for x in pr)


def test_read_only_flux_is_not_held_to_the_senders_q_out():
    """Water a consumer only reads (a crop model reading VIC's transpiration,
    which VIC books as ET) is not a Q_out of the sender; the same legs
    without the flag are a violation."""
    led = Ledger()
    up = Balance(ET=20.0, Q_out=1.0, dS=-21.0, scale=60.0)
    for ro in (True, False):
        tr = [_leg('up', 'down', 'sent', 20.0),
              _leg('up', 'down', 'delivered', 20.0)]
        for x in tr:
            if ro:
                x['read_only'] = True
        rows = _rows(led, dict(up=up))
        pr = led._reconcile_connections(rows, tr)
        assert bool(pr) == (not ro), pr


class Reader(TwoStoreConnector):
    """Same books as the two-store module, its input marked read only."""

    def __init__(self, **k):
        super().__init__(**k)
        self.inputs = tuple(dataclasses.replace(v, read_only=True)
                            for v in self.inputs)


registry.register('reader_r004', lambda **k: Reader(**k), 'test',
                  replace=True)


def test_runtime_passes_a_doubled_export_into_a_read_only_input():
    cfg = _cfg('doubler_r004')
    cfg['modules']['down']['connector'] = 'reader_r004'
    m = TorchVIC.from_dict(cfg).initialize()
    m.run()
    assert all(r['ok'] for r in m.ledger.balances)
    assert any(x.get('read_only') for x in m.ledger.transfers)
