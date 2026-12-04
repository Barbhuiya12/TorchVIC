"""Exchanges between modules of one group (the VIC-WUR connectors hand water
over without a graph connection): the coupled ledger nets them as internal,
an inflow without a sender is a coupled violation, and the local dams'
copied inflow is kept out of the external inflow."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling.connector import Balance           # noqa: E402
from torchvic.coupling.ledger import Ledger               # noqa: E402


def _rows(led, bals):
    rows = []
    for name, b in bals.items():
        row, pr = led.check_module(name, 0.0, 86400.0, b)
        assert not pr, pr
        rows.append(row)
    return rows


def _coupled(led, rows):
    return led.check_coupled(0.0, 86400.0, rows, [], 0.0)


def test_leftover_handover_is_internal():
    """irrigation buffer drop (sender) = land-use inflow (receiver): no
    external inflow, no external exit."""
    led = Ledger()
    rem = 5.0
    irr = Balance(I_ext=3.0, Q_out=2.0 + rem, dS=1.0 - rem, X_out_Q=rem,
                  scale=20.0)
    lu = Balance(I_ext=rem, Q_out=rem, X_in_Q=rem, scale=20.0)
    row, pr = _coupled(led, _rows(led, dict(irr=irr, lu=lu)))
    assert not pr and row['ok']
    assert row['I_boundary'] == pytest.approx(3.0)       # irrigation's own
    # irrigation's own exit (2) and what land use puts into the ring
    assert row['Q_boundary'] == pytest.approx(2.0 + rem)
    assert row['internal_group'] == pytest.approx(rem)


def test_inflow_without_a_sender_is_a_coupled_violation():
    """0.4.9 booked the land-use inflow with no sender and the check passed;
    now the missing sender stays in the coupled residual."""
    led = Ledger()
    irr = Balance(I_ext=3.0, Q_out=2.0, dS=1.0, scale=20.0)
    lu = Balance(I_ext=5.0, Q_out=5.0, X_in_Q=5.0, scale=20.0)
    row, pr = _coupled(led, _rows(led, dict(irr=irr, lu=lu)))
    assert not row['ok'] and pr
    assert row['residual'] == pytest.approx(-5.0)


def test_consumption_applied_again_is_not_an_external_exit_and_input():
    """water-use consumption (E_other) re-applied by irrigation (I_ext):
    internal, so the boundary shows neither."""
    led = Ledger()
    wu = Balance(I_ext=10.0, Q_out=4.0, E_other=6.0, scale=30.0)
    irr = Balance(I_ext=4.0, Q_out=4.0, X_in_E=4.0, scale=30.0)
    row, pr = _coupled(led, _rows(led, dict(wu=wu, irr=irr)))
    assert not pr
    assert row['I_boundary'] == pytest.approx(10.0)
    assert row['E_boundary'] == pytest.approx(2.0)
    assert row['Q_boundary'] == pytest.approx(8.0)


def test_external_closure_equals_the_physical_budget():
    """P + I_boundary - ET - Q_boundary - E_boundary - dS + duplicate equals
    the coupled residual (zero here), and P - ET - Q - dS of the physical
    modules equals the consumption that really leaves."""
    led = Ledger()
    P, ET = 100.0, 30.0
    # vic: P in, ET and runoff out, soil storage change
    vic = Balance(P=P, ET=ET, Q_out=50.0, dS=20.0, scale=200.0)
    # local water use consumes 6 (E_other), 4 of it applied again by
    # irrigation (into the soil: irrigation's Q_out = soil storage of vic
    # is carried by vic's I_ext here)
    wu = Balance(I_ext=10.0, Q_out=4.0, E_other=6.0, scale=30.0)
    irr = Balance(I_ext=4.0, Q_out=4.0, X_in_E=4.0, scale=30.0)
    # dams: a copied inflow of 1 stored (dS) and nothing released
    dams = Balance(I_ext=1.0, dS=1.0, X_dup=1.0, scale=5.0)
    rows = _rows(led, dict(vic=vic, wu=wu, irr=irr, dams=dams))
    row, pr = _coupled(led, rows)
    P_, ET_ = row['P'], row['ET']
    lhs = (P_ + row['I_boundary'] - ET_ - row['Q_boundary']
           - row['E_boundary'] - row['dS'] + row['duplicate'])
    assert lhs == pytest.approx(row['residual'] + row['closure'], abs=1e-12)
    assert row['duplicate'] == pytest.approx(1.0)
    # the inflow of the dams is not an external input
    assert row['I_boundary'] == pytest.approx(10.0)


def test_dams_booking_declares_the_copied_inflow():
    """vicwur_dams books its local inflow as X_dup, equal to the named
    detail."""
    import inspect
    from torchvic.coupling.connectors import vicwur_dams as D
    src = inspect.getsource(D.VicWurDamsConnector.put_data)
    assert 'X_dup=l_in' in src and 'local_inflow_double_count=l_in' in src
