"""The water ledger: every transfer between modules and every module's
balance, per exchange interval, and the checks that reject a step whose
water does not add up.

For one module over an interval [t0, t1) (Balance, volumes in m3):

    R = P + I_ext - ET - Q_out - E_other - dS - closure

P is precipitation from outside the coupled system, I_ext water another
module or the boundary added, ET evaporation and transpiration, Q_out what
left (to another module or out of the domain), E_other other losses, dS the
module's storage change and `closure` the model's own reported balance error
(VIC's OUT_WATER_ERROR: VIC does not close its balance exactly where it
withholds evaporation from a layer at residual, runoff.c:108-133, and the
ledger must not call VIC's known residual a coupling error).

For the coupled domain the transfers between modules cancel: what a module
sends (counted in its Q_out) is either delivered (in the receiver's I_ext) or
still in transit in the runtime's exchange buffers, so

    R_coupled = sum_m R_m + internal_out - internal_in - dS_buffers
                + sum_m X_out_Q - sum_m X_in_Q

where internal_in is measured at the receiver after spatial mapping and
dS_buffers from the buffers' own contents: a mapping that loses or creates
water shows up here. X_out_Q and X_in_Q (below) are zero for a module that
declares no exchange inside its group.

Modules of one group that hand water over without a graph connection (the
VIC-WUR connectors) declare it in their Balance (X_out_Q, X_in_Q, X_in_E,
X_dup, see Balance). The coupled row nets these as internal: the sent and the
received amounts leave Q_boundary / I_boundary / E_boundary, and an inflow
declared as received (X_in_Q) with no matching sender (X_out_Q) stays in
R_coupled, so the check fails. X_dup is water the model holds twice (the
local dams' inflow); it is reported as `duplicate` and kept out of
I_boundary. X_in_E and X_dup have no sender, so R_coupled does not contain
them; they are held to the books instead: no module may receive less than it
declares received (I_ext >= X_in_Q + X_in_E + X_dup + delivered) or send more
than it books (Q_out >= X_out_Q + sent), and the consumed water applied again
may not exceed the water booked as consumed (E_boundary >= 0). With these,

    P + I_boundary - ET - Q_boundary - E_boundary - dS + duplicate
        = R_coupled + closure

Tolerances come from the floating-point precision of the values summed:
|R| <= factor * eps * n_terms * sum(|terms|), eps the dtype's machine
epsilon (2.2e-16 for float64) and n_terms the number of values the terms
were summed from (rounding of a sum of n values grows at most like n eps).
"""
import csv
import math

import torch

#: default safety factor on the precision bound (4: one rounding per
#: operation of the sum, the conversion and the difference)
DEFAULT_FACTOR = 4.0


class BalanceViolation(Exception):
    """A module's or the coupled domain's balance did not close."""


def tolerance(balance, factor=DEFAULT_FACTOR):
    return (factor * balance.eps * max(int(balance.n_terms), 1)
            * balance.magnitude())


def cell_vector(per_cell, factor=DEFAULT_FACTOR):
    """Device side of the per-element check of a Balance.per_cell
    ({'residual': [n] mm, 'scale': [n] mm, 'n_terms': int, 'eps': float}):
    the 4-vector [worst excess, residual there, tolerance there, index]
    (no host sync; a non-finite residual is the worst element)."""
    res = per_cell['residual']
    tol = factor * per_cell['eps'] * max(int(per_cell['n_terms']), 1) \
        * per_cell['scale']
    excess = torch.where(torch.isfinite(res), res.abs() - tol,
                         torch.full_like(res, float('inf')))
    i = torch.argmax(excess).reshape(1)
    # index_select, not excess[i]: indexing by a 0-d tensor reads it on
    # the host
    return torch.cat([excess.index_select(0, i), res.index_select(0, i),
                      tol.index_select(0, i), i.to(res.dtype)])


def cell_result(vec):
    """(ok, worst index, worst residual, its tolerance) from the host
    values of `cell_vector`."""
    e, r, t, ii = vec
    return e <= 0.0, int(ii), r, t


def check_cells(per_cell, factor=DEFAULT_FACTOR):
    """The per-element check of a Balance.per_cell: (ok, worst index, worst
    residual, its tolerance). Works on any device; one host sync."""
    from .hostfetch import host
    return cell_result(host(cell_vector(per_cell, factor)))


_KEYS = ('P', 'I_ext', 'ET', 'Q_out', 'E_other', 'dS', 'closure',
         'X_out_Q', 'X_in_Q', 'X_in_E', 'X_dup')


def gather(balance, F, factor=DEFAULT_FACTOR):
    """Queue every device value of `balance` on the Fetch `F` (no sync);
    `resolve` turns the handles into the host balance after F.run()."""
    import dataclasses
    vals = {k: getattr(balance, k) for k in _KEYS}
    anyt = any(torch.is_tensor(v) for v in list(vals.values())
               + [balance.scale])
    h = {}
    if anyt:
        for k, v in vals.items():
            h[k] = F.add(0.0 if v is None else v)
        h['scale'] = None if balance.scale is None else F.add(balance.scale)
    cell = None
    if balance.per_cell is not None:
        cell = F.add(cell_vector(balance.per_cell, factor))
    det = {k: F.add(v) for k, v in balance.detail.items()
           if torch.is_tensor(v)}
    return (balance, h if anyt else None, cell, det)


def resolve(g):
    import dataclasses
    balance, h, cell, det = g
    if det:
        balance = dataclasses.replace(balance, detail=dict(
            balance.detail, **{k: x.value() for k, x in det.items()}))
    if h is not None:
        kw = {k: h[k].value() for k in _KEYS}
        balance = dataclasses.replace(
            balance, **kw,
            scale=None if h['scale'] is None else h['scale'].value())
    return balance, (None if cell is None else cell_result(cell.value()))


def materialise(balance):
    """`balance` with every term a Python float (one device-to-host copy
    for all of them when they are device tensors)."""
    from .hostfetch import Fetch
    F = Fetch()
    g = gather(balance, F)
    F.run()
    return resolve(g)[0]


class Ledger(object):
    """Rows of transfers and balances, kept as plain floats (cheap to keep
    for a long run, picklable for a checkpoint)."""

    def __init__(self, factor=DEFAULT_FACTOR, on_violation='reject'):
        if on_violation not in ('reject', 'warn'):
            raise ValueError("ledger on_violation must be 'reject' or "
                             "'warn', not %r" % (on_violation,))
        self.factor = float(factor)
        #: largest relative difference between two declarations of one
        #: grid's areas that the runtime accepted as equal: a module books
        #: depth * its own area, the connection moves depth * the kept area
        self.area_rtol = 0.0
        self.on_violation = on_violation
        self.transfers = []
        self.balances = []
        self.coupled = []
        self.warnings = []

    # -- rows -----------------------------------------------------------------
    @staticmethod
    def transfer(source, destination, quantity, amount, units, location,
                 t0, t1, internal=True):
        return dict(source=source, destination=destination,
                    quantity=quantity, amount=float(amount), units=units,
                    location=location, t0=float(t0), t1=float(t1),
                    internal=bool(internal))

    def check_module(self, name, t0, t1, balance, resolved=None):
        """(row, [problems]) for one module's Balance. Terms held as device
        tensors are brought to the host here, once (the only sync), or
        come already on the host in `resolved` = (balance, cell result)
        from `gather`/`resolve` (the runtime batches a whole step or
        window in one copy)."""
        if resolved is None:
            from .hostfetch import Fetch
            F = Fetch()
            g = gather(balance, F, self.factor)
            F.run()
            resolved = resolve(g)
        balance, cres = resolved
        r = balance.residual()
        tol = tolerance(balance, self.factor)
        problems = []
        if not math.isfinite(r) or abs(r) > tol:
            problems.append('%s water balance over [%g, %g) s does not '
                            'close: R = %.6e m3, tolerance %.3e m3 (P %.6e, '
                            'I_ext %.6e, ET %.6e, Q_out %.6e, E_other %.6e, '
                            'dS %.6e, closure %.6e)'
                            % (name, t0, t1, r, tol, balance.P,
                               balance.I_ext, balance.ET, balance.Q_out,
                               balance.E_other, balance.dS,
                               balance.closure))
        cell = None
        if balance.per_cell is not None:
            ok, i, ri, ti = cres
            cell = dict(worst=i, residual_mm=ri, tolerance_mm=ti)
            if not ok:
                problems.append('%s water balance does not close at element '
                                '%d: R = %.6e mm, tolerance %.3e mm'
                                % (name, i, ri, ti))
        row = dict(module=name, t0=float(t0), t1=float(t1), P=balance.P,
                   I_ext=balance.I_ext, ET=balance.ET, Q_out=balance.Q_out,
                   E_other=balance.E_other, dS=balance.dS,
                   closure=balance.closure, X_out_Q=balance.X_out_Q,
                   X_in_Q=balance.X_in_Q, X_in_E=balance.X_in_E,
                   X_dup=balance.X_dup, residual=r, tolerance=tol,
                   eps=balance.eps, n_terms=int(balance.n_terms),
                   ok=not problems, cell=cell, **{
                       'detail_' + k: v for k, v in balance.detail.items()})
        return row, problems

    def check_coupled(self, t0, t1, rows, transfers, dS_buffers,
                      buffer_magnitude=0.0):
        """(row, [problems]) for the coupled domain over [t0, t1), from the
        module rows of the interval and its transfers (see module doc)."""
        R = sum(r['residual'] for r in rows)
        out_ = sum(x['amount'] for x in transfers
                   if x['internal'] and x.get('leg') == 'sent')
        in_ = sum(x['amount'] for x in transfers
                  if x['internal'] and x.get('leg') == 'delivered')
        # exchanges inside a module group: what one module sent must be
        # what another received (an inflow without a sender stays in Rc)
        x_out = sum(r.get('X_out_Q', 0.0) for r in rows)
        x_in = sum(r.get('X_in_Q', 0.0) for r in rows)
        x_inE = sum(r.get('X_in_E', 0.0) for r in rows)
        dup = sum(r.get('X_dup', 0.0) for r in rows)
        Rc = R + out_ - in_ - dS_buffers + x_out - x_in
        tol = sum(r['tolerance'] for r in rows) + self.factor * \
            2.220446049250313e-16 * (abs(out_) + abs(in_) + abs(x_out)
                                     + abs(x_in) + abs(buffer_magnitude)) * 4
        row = dict(t0=float(t0), t1=float(t1), residual=Rc, tolerance=tol,
                   internal_sent=out_, internal_delivered=in_,
                   dS_buffers=dS_buffers,
                   P=sum(r['P'] for r in rows),
                   ET=sum(r['ET'] for r in rows),
                   dS=sum(r['dS'] for r in rows) + dS_buffers,
                   Q_boundary=sum(r['Q_out'] for r in rows) - out_ - x_out,
                   I_boundary=sum(r['I_ext'] for r in rows) - in_ - x_in
                   - x_inE - dup,
                   E_boundary=sum(r['E_other'] for r in rows) - x_inE,
                   closure=sum(r['closure'] for r in rows),
                   duplicate=dup, internal_group=x_in + x_inE)
        problems = self._reconcile_connections(rows, transfers)
        # X_in_E has no sender in the graph, so R_c cannot see it: consumed
        # water applied again must not exceed the water the modules booked
        # as consumed (E_boundary below zero is water consumed twice)
        e_slack = sum(self._amount_slack(r, abs(r['E_other']) + abs(
            r.get('X_in_E', 0.0))) for r in rows)
        if not math.isfinite(row['E_boundary']) or row['E_boundary'] < -e_slack:
            problems.append('coupled water balance over [%g, %g) s does not '
                            'close: the water declared as consumed water '
                            'applied again (X_in_E %.6e m3) exceeds the '
                            'E_other the modules booked (%.6e m3)'
                            % (t0, t1, x_inE,
                               sum(r['E_other'] for r in rows)))
        if not math.isfinite(Rc) or abs(Rc) > tol:
            problems.append('coupled water balance over [%g, %g) s does not '
                            'close: R = %.6e m3, tolerance %.3e m3 (sent '
                            '%.6e, delivered %.6e, in transit change %.6e)'
                            % (t0, t1, Rc, tol, out_, in_, dS_buffers))
        row['ok'] = not problems
        return row, problems

    #: fewest values taken as summed into a module's terms (see _amount_slack)
    MIN_TERMS = 10000

    def _amount_slack(self, row, magnitude):
        """Rounding allowance for comparing two sums of the same water: the
        precision of the values summed (eps, the number of terms) times the
        size of the water compared. Unlike the module's tolerance it does not
        include the storage totals, so it stays tight on a large domain."""
        eps = row.get('eps', 2.220446049250313e-16)
        # a module's n_terms counts the terms of its balance, not the cells
        # or steps that were summed into them; at least MIN_TERMS values are
        # taken as summed (still far below any error worth finding)
        return (self.factor * eps * max(int(row.get('n_terms', 1)),
                                        self.MIN_TERMS) * magnitude)

    def _reconcile_connections(self, rows, transfers):
        """Problems where a module's own Balance does not cover its flux
        connections. R_c above takes each connection's water from the
        measured export (sent) and mapped input (delivered), so it cancels
        for any export; it only stands for the modules' books if

            Q_out - X_out_Q >= sent,   I_ext - X_in_Q - X_in_E - X_dup >= delivered

        for every module (the rest of Q_out / I_ext leaves / enters the
        coupled domain). An export the sender did not book as an outflow,
        or an input the receiver did not book as an inflow, is water made
        or lost through the connection."""
        sent, got = {}, {}
        for x in transfers:
            # an input that only reads water booked elsewhere (read_only)
            # is not water the sender must book as Q_out
            if not x['internal'] or x.get('read_only'):
                continue
            if x.get('leg') == 'sent':
                sent[x['source']] = sent.get(x['source'], 0.0) + x['amount']
            elif x.get('leg') == 'delivered':
                got[x['destination']] = (got.get(x['destination'], 0.0)
                                         + x['amount'])
        per = {}
        for r in rows:
            a = per.setdefault(r['module'], dict(Q=0.0, I=0.0, slack=0.0))
            a['Q'] += r['Q_out'] - r.get('X_out_Q', 0.0)
            a['I'] += (r['I_ext'] - r.get('X_in_Q', 0.0)
                       - r.get('X_in_E', 0.0) - r.get('X_dup', 0.0))
            a['slack'] += self._amount_slack(r, abs(r['Q_out'])
                                             + abs(r['I_ext']))
        problems = []
        # the exchange terms a module declares are parts of its Q_out / I_ext
        for r in rows:
            sl = self._amount_slack(r, abs(r['Q_out']) + abs(r['I_ext']))
            for what, whole, part in (
                    ('Q_out', r['Q_out'], r.get('X_out_Q', 0.0)),
                    ('I_ext', r['I_ext'], r.get('X_in_Q', 0.0)
                     + r.get('X_in_E', 0.0) + r.get('X_dup', 0.0))):
                if part > 0 and whole - part < -sl:
                    problems.append(
                        '%s: coupled water balance does not close: module '
                        '%s declares %.6e m3 of its %s as an exchange inside '
                        'its group but books %.6e m3'
                        % (r['module'], r['module'], part, what, whole))
        for name, a in per.items():
            s_, g_ = sent.get(name, 0.0), got.get(name, 0.0)
            slack = a['slack'] + self.factor * 2.220446049250313e-16 * (
                abs(s_) + abs(g_)) + self.area_rtol * (abs(s_) + abs(g_))
            for what, booked, moved in (('Q_out', a['Q'], s_),
                                        ('I_ext', a['I'], g_)):
                # only water that went through a connection is compared: a
                # module's net I_ext / Q_out may carry other, negative terms
                # (water taken out of its soil, a river that loses water),
                # which say nothing about the connections
                if moved <= 0:
                    continue
                if not math.isfinite(booked - moved) or booked - moved < -slack:
                    problems.append(
                        '%s: coupled water balance does not close: module '
                        '%s %s %.6e m3 is less than the water %s through '
                        'its connections (%.6e m3), tolerance %.3e m3'
                        % (name, name, what, booked,
                           'sent' if what == 'Q_out' else 'received',
                           moved, slack))
        return problems

    def accept(self, module_rows, coupled_row, transfers):
        self.balances.extend(module_rows)
        if coupled_row is not None:
            self.coupled.append(coupled_row)
        self.transfers.extend(transfers)

    # -- summaries -------------------------------------------------------------
    def totals(self, module=None):
        rows = [r for r in self.balances
                if module is None or r['module'] == module]
        keys = ('P', 'I_ext', 'ET', 'Q_out', 'E_other', 'dS', 'closure',
                'residual')
        return {k: sum(r[k] for r in rows) for k in keys}

    def state(self):
        return dict(factor=self.factor, on_violation=self.on_violation,
                    transfers=list(self.transfers),
                    balances=list(self.balances), coupled=list(self.coupled),
                    warnings=list(self.warnings))

    def load(self, blob):
        self.factor = blob['factor']
        self.on_violation = blob['on_violation']
        self.transfers = list(blob['transfers'])
        self.balances = list(blob['balances'])
        self.coupled = list(blob['coupled'])
        self.warnings = list(blob.get('warnings', []))

    #: the fixed leading columns of ledger.csv (later columns: the group
    #: exchange terms, the element-wise check, then every `detail_*` a
    #: connector reported)
    MODULE_COLUMNS = ['module', 't0', 't1', 'P', 'I_ext', 'ET', 'Q_out',
                      'E_other', 'dS', 'closure', 'residual', 'tolerance',
                      'ok']
    EXCHANGE_COLUMNS = ['X_out_Q', 'X_in_Q', 'X_in_E', 'X_dup']
    #: the element-wise check of a module that reports per-element terms
    #: (empty for the others): the worst element, its residual and its
    #: tolerance in mm
    CELL_COLUMNS = ['cell_worst', 'cell_residual_mm', 'cell_tolerance_mm']

    @staticmethod
    def _write_rows(path, rows, lead):
        """CSV of dict `rows`: the columns `lead`, then any other key in the
        order first seen; a missing value is empty. A key that holds a dict,
        list or tuple in any row is left out, so that no column mixes
        scalars with the repr of a container."""
        nested = {k for r in rows for k, v in r.items()
                  if isinstance(v, (dict, list, tuple))}
        keys = list(lead)
        for r in rows:
            for k in r:
                if k not in keys and k not in nested:
                    keys.append(k)
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval='',
                               extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        return path

    @staticmethod
    def _flat(row):
        """`row` with its element-wise check ({'worst', 'residual_mm',
        'tolerance_mm'}, or None) spread over the CELL_COLUMNS."""
        # eps and n_terms are the precision of the sums, kept in memory for
        # the reconciliation; they are not part of the written file
        flat = {k: v for k, v in row.items()
                if k not in ('cell', 'eps', 'n_terms')}
        cell = row.get('cell')
        if cell is not None:
            flat.update(cell_worst=cell['worst'],
                        cell_residual_mm=cell['residual_mm'],
                        cell_tolerance_mm=cell['tolerance_mm'])
        return flat

    def write_csv(self, path):
        """The module balance rows as CSV (one row per module and
        interval): the balance terms, the group exchange terms (X_out_Q,
        X_in_Q, X_in_E, X_dup), the element-wise check (cell_worst,
        cell_residual_mm, cell_tolerance_mm; empty for a module without
        per-element terms) and the connectors' `detail_*` values."""
        return self._write_rows(
            path, [self._flat(r) for r in self.balances],
            self.MODULE_COLUMNS + self.EXCHANGE_COLUMNS + self.CELL_COLUMNS)

    def write_coupled_csv(self, path):
        """The coupled-domain rows as CSV (one row per checked interval):
        the residual R_c and its tolerance, the water sent
        (`internal_sent`) and delivered (`internal_delivered`) between the
        modules, the change of the water held in the exchange buffers
        (`dS_buffers`), and the boundary terms. A run with no coupled row
        writes the header only."""
        return self._write_rows(
            path, self.coupled,
            ['t0', 't1', 'residual', 'tolerance', 'ok', 'P', 'ET', 'dS',
             'Q_boundary', 'I_boundary', 'E_boundary', 'closure',
             'duplicate', 'internal_group', 'internal_sent',
             'internal_delivered', 'dS_buffers'])

    def write_transfers_csv(self, path):
        """Every transfer leg between modules as CSV (source, destination,
        quantity, amount in m3, interval, 'sent' or 'delivered'). A run
        with no transfer writes the header only."""
        return self._write_rows(
            path, self.transfers,
            ['source', 'destination', 'quantity', 'leg', 'amount', 'units',
             'location', 't0', 't1', 'internal'])
