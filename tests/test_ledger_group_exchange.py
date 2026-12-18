"""Exchanges between modules of one group (the VIC-WUR connectors hand water
over without a graph connection): the coupled ledger nets them as internal,
an inflow without a sender is a coupled violation, and the local dams'
copied inflow is kept out of the external inflow."""
import os
import re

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


def test_coupled_residual_is_the_documented_formula():
    """docs/WATER_ACCOUNTING.md and the ledger's module doc give

        R_coupled = sum R_m + sent - delivered - dS_buffers
                    + sum X_out_Q - sum X_in_Q

    Modules that do not close, transfers and buffers that do not cancel:
    the coupled residual is that sum, term by term."""
    led = Ledger()
    bals = dict(
        a=Balance(P=7.0, I_ext=3.0, ET=2.0, Q_out=6.0, dS=1.5, X_out_Q=4.0,
                  scale=30.0),
        b=Balance(I_ext=5.0, Q_out=1.0, E_other=0.5, dS=-0.25, X_in_Q=4.5,
                  scale=30.0),
        c=Balance(I_ext=2.0, Q_out=2.5, dS=0.75, X_in_E=1.0, X_dup=0.5,
                  scale=30.0))
    rows = [led.check_module(n, 0.0, 86400.0, b)[0] for n, b in bals.items()]
    sent, delivered, dSb = 3.0, 2.5, 0.25
    transfers = [Ledger.transfer('a', 'b', 'q', sent, 'm3', 'g', 0.0, 86400.0)
                 | dict(leg='sent'),
                 Ledger.transfer('a', 'b', 'q', delivered, 'm3', 'g', 0.0,
                                 86400.0) | dict(leg='delivered')]
    row, _ = led.check_coupled(0.0, 86400.0, rows, transfers, dSb)
    expected = (sum(b.residual() for b in bals.values()) + sent - delivered
                - dSb + sum(b.X_out_Q for b in bals.values())
                - sum(b.X_in_Q for b in bals.values()))
    assert row['residual'] == pytest.approx(expected, abs=1e-12)
    # the identity of the coupled row holds for the same unbalanced rows
    lhs = (row['P'] + row['I_boundary'] - row['ET'] - row['Q_boundary']
           - row['E_boundary'] - row['dS'] + row['duplicate'])
    assert lhs == pytest.approx(row['residual'] + row['closure'], abs=1e-12)


def test_docs_state_the_coupled_residual_with_the_group_terms():
    """The page names the group terms in the displayed R_coupled formula."""
    here = os.path.dirname(os.path.abspath(__file__))
    text = open(os.path.join(os.path.dirname(here), 'docs',
                             'WATER_ACCOUNTING.md'), encoding='utf-8').read()
    formula = re.search(r'R_coupled = sum_m R_m[^\n]*\n[^\n]*\n', text)
    assert formula, 'the Coupled balance formula is missing'
    assert re.sub(r'\s+', ' ', formula.group(0)).strip() == (
        'R_coupled = sum_m R_m + sent - delivered - dS_buffers '
        '+ sum_m X_out_Q - sum_m X_in_Q')


def test_documented_release_number_is_the_package_version():
    """The pages that name the current release (README, landing page,
    citation, limitations, CITATION.cff) read the package's version."""
    import torchvic
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)

    def text(*parts):
        return open(os.path.join(repo, *parts), encoding="utf-8").read()

    v = torchvic.__version__
    assert re.search(r'^version: %s$' % re.escape(v), text('CITATION.cff'),
                     re.M)
    assert '| Release | %s |' % v in text('README.md')
    assert ('This is the documentation for TorchVIC %s.' % v
            in text('docs', 'index.md'))
    assert '\n> %s, GPL-3.0-or-later' % v in text('README.md')
    citing = text('docs', 'about', 'citing.md')
    assert '\n> %s, GPL-3.0-or-later' % v in citing
    assert 'version = {%s},' % v in citing
    assert text('docs', 'about', 'limitations.md').startswith(
        '# Known limitations of TorchVIC %s\n' % v)
