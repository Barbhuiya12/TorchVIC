# Water accounting

The runtime keeps a ledger (`torchvic/coupling/ledger.py`) of every module's
water balance and of every transfer between modules, per exchange interval,
and refuses to commit a step whose water does not add up.

## Module balance

Over an interval, in m3 over the module's domain (and in mm per element):

    R = P + I_ext - ET - Q_out - E_other - dS - closure

| term | meaning |
|---|---|
| P | precipitation from outside the coupled system |
| I_ext | water another module or the boundary added (delivered inputs) |
| ET | evaporation, transpiration, sublimation |
| Q_out | water that left: to another module (a flux export) or out of the domain |
| E_other | other losses |
| dS | the module's storage change |
| closure | the model's own reported balance error, declared so the ledger does not call a model's known residual a coupling error |

### VIC

From VIC's own per-step outputs over the interval (mm per cell; volumes with
the domain's cell area x land fraction):

    P      = sum(OUT_RAINF + OUT_SNOWF) - precip_add
    I_ext  = precip_add + soil_add (+ soil_add_unmet)
    ET     = sum(OUT_EVAP)                    (incl. sublimation, put_data.c:626)
    Q_out  = sum(OUT_RUNOFF + OUT_BASEFLOW) (+ soil_add_unmet)
    dS     = sum(OUT_DELSOILMOIST + OUT_DELSWE + OUT_DELINTERCEPT) + soil_add
    closure= sum(OUT_WATER_ERROR)             (put_data.c:531-544)

So VIC alone closes to VIC's own closure: R is VIC's water error recomputed
from its reported fluxes and storage changes, minus VIC's reported error,
and is zero to rounding. VIC's OUT_WATER_ERROR is not zero everywhere (VIC
withholds evaporation from a layer at residual moisture and still reports it,
runoff.c:108-133); the ledger reports it as `closure` and does not hide it.

Between intervals the VIC connector also checks continuity: an interval must
open on the storage the previous one closed on (VIC's report totals carried
in its state) plus any `soil_add`; a state that was not carried shows here.

Routing inside `basin.simulate` (the unit-hydrograph discharge) is a
diagnostic of the runoff that left the cells, not a store of the cell, as in
VIC; runoff and baseflow leave VIC's balance in Q_out.

The lake store is not in the ledger: with LAKES TRUE the VIC balance check is
switched off for the run, and the log says so.

### Flood (two-way)

From the engine's float64 accumulators over the interval (m3, whole
hydraulic grid; [flood connector](connectors/flood.md#two-way-coupling)):

    I_ext  = runoff + river inflow handed over + infiltration_unmet
    Q_out  = returned (per outlet, to routing) + lost edge outflow
             + infiltration (to VIC soil_add)
    E_other= open-water evaporation
    dS     = change of sum(depth) x dx^2
    closure= -clamp (water a negative-depth reset created; 0 normally)

Routing counts the hand-over as a withdrawal (Q_out) and the return as an
injection (I_ext); VIC counts the infiltration as soil_add (I_ext, dS) and
the unmet part as Q_out. All three transfers cancel in the coupled balance.

## Coupled balance

Transfers between modules cancel. What a producer sends into a flux
connection (its Q_out) is either delivered (the consumer's I_ext, measured
after spatial mapping, at the consumer) or still in transit in the
connection's buffer:

    R_coupled = sum_m R_m + sent - delivered - dS_buffers
                + sum_m X_out_Q - sum_m X_in_Q

with dS_buffers from the buffers' own contents before mapping. `X_out_Q` and
`X_in_Q` are the exchanges inside a module group (next section); they are
zero for a module that declares none. A
non-conservative mapping, a buffer that loses an entry, or a module that
counts a transfer differently from its partner does not close. The sent and
delivered amounts are measured from the exports and the mapped inputs, so
`R_coupled` cancels them whatever a module booked; two checks tie them to the
modules' own books: a module's `Q_out` (less `X_out_Q`) must be at least what
it sent through its connections, and its `I_ext` (less `X_in_Q`, `X_in_E` and
`X_dup`) at least what it received. A connector that exports more than it
declared as an outflow, or an input it does not book, is a violation. Every ledger
row records source, destination, quantity, amount (m3), units, location
(grid), and the interval.

### Exchanges inside a module group

Modules of one group that hand water over without a graph connection (the
VIC-WUR connectors) declare it in their balance with four optional terms, all
volumes in m3 and parts of `Q_out` or `I_ext`:

| term | part of | meaning |
|---|---|---|
| `X_out_Q` | `Q_out` | sent to another module of the group |
| `X_in_Q` | `I_ext` | received from another module's `Q_out` |
| `X_in_E` | `I_ext` | received from another module's `E_other` (consumed water that is applied again) |
| `X_dup` | `I_ext` | water the group holds twice (the local dams' inflow is a copy of runoff that the router also routes); it has no sender |

The reservoir module is another such pair with the routing module: the water the dams take from the router and the release and spill they give back to it travel inside the router's step, not through a connection. The reservoir module declares what it takes as `X_in_Q` and what it returns as `X_out_Q`, and the routing module declares the water withdrawn and injected at the reservoirs' sites as `X_out_Q` and `X_in_Q`, so these amounts are not in `Q_boundary` and `I_boundary`: with the reservoirs, `Q_boundary` is the discharge at the outlets plus the water the dams supply to users, and `I_boundary` is zero when nothing enters from outside.

The coupled row nets them as internal: they leave `Q_boundary`, `I_boundary`
and `E_boundary`, `X_dup` is reported as `duplicate`, and an inflow declared
as received (`X_in_Q`) with no matching sender (`X_out_Q`) stays in
`R_coupled`, so the check fails. The coupled row reports

    P + I_boundary - ET - Q_boundary - E_boundary - dS + duplicate
        = R_coupled + closure

with `I_boundary = sum I_ext - delivered - X_in_Q - X_in_E - X_dup`,
`Q_boundary = sum Q_out - sent - X_out_Q` and
`E_boundary = sum E_other - X_in_E`. `X_in_E` and `X_dup` have no sender, so
they are not part of `R_coupled`: they are only subtracted from the boundary
terms, and `E_boundary` or `I_boundary` turning negative would show a
declaration larger than the water booked elsewhere.

## Tolerances

From the precision of what was summed: |R| <= factor x eps x n_terms x
sum|terms|, eps the dtype's machine epsilon (2.2e-16 for float64), n_terms
the number of values summed (rounding of a sum of n values grows at most
like n eps), factor 4 by default (`ledger.factor`). The same rule applies
per element. For VIC the magnitudes include the storage totals (soil, pack,
canopy) at every step: the DEL terms and the water error are differences of
those totals, so their rounding is relative to the storage, not to the small
change. A violation rejects the step (`ledger.on_violation: reject`) or
is recorded (`warn`).
The two precision values (eps, n_terms) stay in memory for the reconciliation; ledger.csv does not write them.

The bound is a worst case: it grows like `n_terms`, the number of values summed
(for VIC `n_terms = (8 n + 8) x cells`), and its magnitude includes the storage
totals of every step of the window, whereas the rounding of a sum of independent
terms grows more slowly (like `sqrt(n)`). The bound is therefore loose on a large
domain. For VIC's Stehekin sample (20 cells, 5-day windows of 24 steps a day) the
module tolerance is 1.36 m3 for a rain of 1.18e7 m3, 1.15e-7 of the rain, with a
residual of 0 m3; the same formula on 291,273 cells gives about 1.7e-3 of the rain
(computed from the formula, not a measured run). The per-cell check of VIC
(`tolerance_mm`, 6.7e-8 mm on the sample) does not grow with the domain and stays
tight. For the water exchanged between modules the check does not rely on the
module tolerance: each module's declared `Q_out` and `I_ext` must cover what it
sent and received through its connections, with an allowance that uses the water
compared only (`eps x n_terms x` that water), so that an exchange error of a
tenth of a percent is found on a domain-size run too.

## Cost

The ledger's sums are formed on the device; the host reads one small vector
per check.

## Outputs

`output.ledger: true` (with `ledger.enabled: true`) writes to `output.dir`:

* `ledger.csv`: one row per module and interval, with the balance terms, the
  group exchange terms (`X_out_Q`, `X_in_Q`, `X_in_E`, `X_dup`), the
  element-wise check (`cell_worst`, `cell_residual_mm`, `cell_tolerance_mm`:
  the worst element, its residual and its tolerance in mm, empty for a
  module that reports no per-element terms) and the `detail_*` values the
  connector reports;
* `coupled.csv`: one row per checked interval of the coupled domain, with the
  residual `R_c` and its tolerance, the water sent (`internal_sent`) and
  delivered (`internal_delivered`) between the modules, the change of the
  water held in the exchange buffers over the interval (`dS_buffers`), and
  the boundary terms (`Q_boundary`, `I_boundary`, `E_boundary`, `duplicate`,
  `closure`);
* `transfers.csv`: every transfer between modules, one row per leg
  (`sent` or `delivered`) with its amount in m3;
* `run_report.json`: backends that ran, timing of compute / validate /
  ledger / commit, totals per module, warnings. Which timer holds the host copy
  of the checks depends on `ledger.speculate` and `ledger.check_every`, and on
  a GPU the four do not always add up to the run time: see the Notes of
  [Performance](performance.md).

Every run writes `ledger.csv`, `coupled.csv` and `transfers.csv`. A run
with no coupled row or no transfer between modules (a single module, for
example) writes the header of that file only, so the files of an earlier run in the same
directory are replaced, never left beside the new `ledger.csv`.
