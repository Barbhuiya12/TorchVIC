"""A run leaves the whole ledger on disk: module rows with the group
exchange terms and details, the coupled rows (R_c per interval) and every
transfer leg."""
import csv
import os
import sys

import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from torchvic.coupling import TorchVIC                       # noqa: E402
from torchvic.coupling.connector import Balance              # noqa: E402
from torchvic.coupling.ledger import Ledger                  # noqa: E402


def _read(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def test_module_csv_has_the_exchange_terms_and_details(tmp_path):
    led = Ledger()
    b = Balance(I_ext=3.0, Q_out=7.0, dS=-4.0, X_out_Q=5.0, X_dup=1.0,
                scale=20.0, detail={'leftover_to_landuse': 5.0})
    row, pr = led.check_module('irr', 0.0, 86400.0, b)
    assert not pr
    led.balances.append(row)
    rows = _read(led.write_csv(str(tmp_path / 'ledger.csv')))
    assert rows[0]['module'] == 'irr'
    assert float(rows[0]['X_out_Q']) == 5.0 and float(rows[0]['X_dup']) == 1.0
    assert float(rows[0]['detail_leftover_to_landuse']) == 5.0
    # the leading columns are kept
    assert list(rows[0])[:3] == ['module', 't0', 't1']


def _cell_balance(residual):
    """A Balance that reports per-element terms (as VIC, two_store and
    wateruse do): the element-wise check then puts a dict in the row."""
    per_cell = dict(residual=torch.tensor([0.0, residual],
                                          dtype=torch.float64),
                    scale=torch.ones(2, dtype=torch.float64), n_terms=4,
                    eps=2.220446049250313e-16)
    return Balance(I_ext=3.0, Q_out=3.0, per_cell=per_cell)


@pytest.mark.parametrize('cell_first', [True, False])
def test_module_csv_with_and_without_per_cell_has_no_cell_column(
        tmp_path, cell_first):
    led = Ledger()
    bals = [Balance(I_ext=2.0, Q_out=2.0), _cell_balance(1e-20)]
    names = ['plain', 'cells']
    if cell_first:
        bals, names = bals[::-1], names[::-1]
    for n, b in zip(names, bals):
        row, pr = led.check_module(n, 0.0, 86400.0, b)
        assert not pr
        led.balances.append(row)
    assert isinstance(led.balances[names.index('cells')]['cell'], dict)
    path = led.write_csv(str(tmp_path / 'ledger.csv'))
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    header = text.splitlines()[0].split(',')
    assert 'cell' not in header and '{' not in text
    assert header[-3:] == Ledger.CELL_COLUMNS
    by = {r['module']: r for r in _read(path)}
    # the worst element (index 1) and its numbers on the module that has
    # them, empty on the one that has not
    assert by['cells']['cell_worst'] == '1'
    assert float(by['cells']['cell_residual_mm']) == pytest.approx(1e-20)
    assert float(by['cells']['cell_tolerance_mm']) > 0.0
    assert [by['plain'][k] for k in Ledger.CELL_COLUMNS] == ['', '', '']
    # writing the file leaves the rows in memory as they were
    assert isinstance(led.balances[names.index('cells')]['cell'], dict)


def test_container_value_never_becomes_a_column(tmp_path):
    rows = [dict(a=1, k=None, z=7), dict(a=2, k={'x': 1}, z=8),
            dict(a=3, k=[1, 2], z=9)]
    path = Ledger._write_rows(str(tmp_path / 'r.csv'), rows, ['a'])
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    assert text.splitlines()[0] == 'a,z' and '{' not in text
    assert '[' not in text


def test_mixed_coupled_run_writes_a_clean_ledger(tmp_path):
    """Modules with a per-element check (VIC, two_store, wateruse) next to
    modules without one, the mix of the shipped coupled configurations:
    here a two_store sink behind a groundwater module fed by a plain
    source."""
    from test_coupling_groundwater import _run
    m = _run(5, 'cpu', sink=True)
    m.initialize()
    m.run()
    assert {r['module']: r['cell'] is not None
            for r in m.ledger.balances} == dict(src=False, groundwater=False,
                                                sink=True)
    path = m.ledger.write_csv(str(tmp_path / 'ledger.csv'))
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    header = text.splitlines()[0].split(',')
    assert 'cell' not in header and '{' not in text
    assert header[:13] == Ledger.MODULE_COLUMNS
    assert header[13:17] == Ledger.EXCHANGE_COLUMNS
    assert header[17:20] == Ledger.CELL_COLUMNS
    assert all(c.startswith('detail_') for c in header[20:]) and \
        len(header) > 20
    rows = _read(path)
    assert len(rows) == len(m.ledger.balances)
    for r in rows:
        assert (r['cell_worst'] != '') == (r['module'] == 'sink')


def test_toy_run_writes_ledger_coupled_and_transfers(tmp_path):
    m = TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=4),
        modules=dict(up=dict(connector='two_store', n=2, grid='g'),
                     down=dict(connector='two_store', n=2, grid='g',
                               precip=0.5)),
        connections=[{'from': 'up.outflow', 'to': 'down.inflow'}],
        output=dict(dir=str(tmp_path))))
    m.initialize()
    m.run()
    paths = m.finalize()
    names = sorted(p.rsplit('/', 1)[-1] for p in paths)
    assert names == ['coupled.csv', 'ledger.csv', 'run_report.json',
                     'transfers.csv']
    coupled = _read(tmp_path / 'coupled.csv')
    assert len(coupled) == len(m.ledger.coupled) > 0
    assert all(r['ok'] == 'True' for r in coupled)
    assert abs(float(coupled[0]['internal_sent'])
               - m.ledger.coupled[0]['internal_sent']) < 1e-9
    legs = _read(tmp_path / 'transfers.csv')
    assert {r['leg'] for r in legs} == {'sent', 'delivered'}
    sent = sum(float(r['amount']) for r in legs if r['leg'] == 'sent')
    got = sum(float(r['amount']) for r in legs if r['leg'] == 'delivered')
    assert sent == pytest.approx(got, rel=1e-12)


def _toy(tmp_path, two):
    mods = dict(up=dict(connector='two_store', n=2, grid='g'))
    conns = []
    if two:
        mods['down'] = dict(connector='two_store', n=2, grid='g', precip=0.5)
        conns = [{'from': 'up.outflow', 'to': 'down.inflow'}]
    m = TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=4), modules=mods,
        connections=conns, output=dict(dir=str(tmp_path))))
    m.initialize()
    m.run()
    return m, sorted(p.rsplit('/', 1)[-1] for p in m.finalize())


def test_rerun_without_transfers_leaves_no_file_of_the_earlier_run(tmp_path):
    """A single-module run into the directory of a two-module run: the
    coupled rows and the transfers of the earlier run must not stay beside
    the new ledger.csv."""
    m, names = _toy(tmp_path, two=True)
    assert len(_read(tmp_path / 'coupled.csv')) == len(m.ledger.coupled) > 0
    assert len(_read(tmp_path / 'transfers.csv')) == len(m.ledger.transfers) > 0
    n_two = len(_read(tmp_path / 'ledger.csv'))

    m, names = _toy(tmp_path, two=False)
    assert not m.ledger.coupled and not m.ledger.transfers
    assert names == ['coupled.csv', 'ledger.csv', 'run_report.json',
                     'transfers.csv']
    # no row of the earlier run is left: the files hold their header only
    assert _read(tmp_path / 'coupled.csv') == []
    assert _read(tmp_path / 'transfers.csv') == []
    with open(tmp_path / 'coupled.csv', encoding='utf-8') as fh:
        head = fh.read().splitlines()
    assert head == [','.join(['t0', 't1', 'residual', 'tolerance', 'ok', 'P',
                              'ET', 'dS', 'Q_boundary', 'I_boundary',
                              'E_boundary', 'closure', 'duplicate',
                              'internal_group', 'internal_sent',
                              'internal_delivered', 'dS_buffers'])]
    with open(tmp_path / 'transfers.csv', encoding='utf-8') as fh:
        head = fh.read().splitlines()
    assert head == ['source,destination,quantity,leg,amount,units,location,'
                    't0,t1,internal']
    # ledger.csv is the new run's
    rows = _read(tmp_path / 'ledger.csv')
    assert {r['module'] for r in rows} == {'up'}
    assert len(rows) == len(m.ledger.balances) < n_two


def test_empty_writers_hold_the_header_only(tmp_path):
    led = Ledger()
    c = led.write_coupled_csv(str(tmp_path / 'c.csv'))
    t = led.write_transfers_csv(str(tmp_path / 't.csv'))
    for path, first in ((c, 't0'), (t, 'source')):
        with open(path, encoding='utf-8') as fh:
            lines = fh.read().splitlines()
        assert len(lines) == 1 and lines[0].split(',')[0] == first


def test_precision_fields_stay_out_of_the_written_file(tmp_path):
    """eps and n_terms are kept in memory for the reconciliation only."""
    flat = Ledger._flat({'module': 'm', 'eps': 2.2e-16, 'n_terms': 5})
    assert flat == {'module': 'm'}
