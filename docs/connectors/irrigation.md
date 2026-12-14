# Irrigation and human water use connector

This page covers the lumped irrigation connector, which works from the
cell-mean soil moisture. The per-tile irrigation of VIC-WUR
(`vicwur_irrigation`) is described in [VIC-WUR](vicwur.md).

## What it does

The irrigation connector (`WaterUseConnector`, registry name `irrigation`,
`torchvic/coupling/connectors/wateruse.py`) adds irrigation and other human
water use to a coupled run. Its engine, `torchvic.wateruse.WaterUseEngine`,
implements the equations of VIC-WUR (Droppers et al., 2020; see
[References](../about/references.md)) as independent PyTorch code. No VIC-WUR
source file is copied. VIC-WUR itself is GPL-2.0 code, available at
<https://github.com/wur-wsg/VIC>. Each exchange interval (one day by default)
the connector computes demand, allocates it to sources, delivers the irrigation
water to VIC layer 0 and returns the losses; the steps are under
[Technical details](#technical-details). The example configuration is
`configs/vic_irrigation.yaml`.

## When to use it

* Use it when irrigation and other sector withdrawals are needed on top of VIC
  and the cell-mean soil moisture is enough to decide the demand.
* Use it with the [crop connector](crop.md) when the growing season and the
  rooting depth should come from a crop model.
* Do not use it when you need per-tile irrigation, paddy-rice saturated
  conductivity, remote withdrawals or non-renewable groundwater; use the
  VIC-WUR connectors ([VIC-WUR](vicwur.md)).
* Do not use it when withdrawals must come from the routed river and from dams;
  see [River routing](river.md) and the slots named under
  [Sources](#sources).

## Inputs

Connection inputs, received from other modules:

| input | file or variable | unit | meaning |
|---|---|---|---|
| `soil_moisture` | `vic.soil_moisture` (cell, layer) | mm | VIC layer moisture at the end of the interval; the demand is computed from it |
| `soil_unmet` | `vic.soil_add_unmet` (cell) | mm | what VIC could not add under the layer capacity (`soil_add_mode: cap`); returned to the leftover store |
| `season` | `crop.crop_active` (cell), optional | 1 | 1 where the irrigation season is open; otherwise the calendar window is used |
| `root_depth` | `crop.root_depth` (cell), optional | m | rooting depth from the crop connector; layers whose top lies above it are rooted |
| `gw_pumped` | `groundwater.pumping` (cell), only with `groundwater: true`, `lag: 1` | m3 | water the wells delivered |

Configuration inputs. The default column is the value the connector uses when
the option is not given.

| input | file or variable | unit | default | meaning |
|---|---|---|---|---|
| irrigated tiles | `irrigated_tiles` | none | all tiles of the cell | tiles of the cell that are irrigated |
| irrigated fraction | `irrigated_fraction` (file and variable) | none | the cover fraction of the irrigated tiles | irrigated fraction of the cell; demand arises there |
| season window | `season` with `start_doy`, `end_doy` | day of year | open all year (1 to 366) | calendar growing season |
| critical point | `wcr_fract`, else `Wcr_FRACT` in the parameter file, else the case's `w_crit_mm` | none | placeholder 0.35 of the layer's maximum moisture, announced in the run log | critical point Wcr of the rooted layers; the order and the error cases are under [Demand](#demand) |
| field capacity | `wfc_fract` | none | Wcr / 0.7 | field capacity Wfc of the rooted layers |
| irrigation efficiency | `efficiency` | none | 0.7 | application efficiency of irrigation water; the demand is the soil's requirement divided by the efficiency times (1 minus the conveyance loss); the engine keeps the efficiency between 0.05 and 1 |
| conveyance loss | `conveyance_loss` (irrigation); `other.conveyance_loss` (per other sector) | none | 0.1 | share of the withdrawal lost in conveyance |
| groundwater fraction | `gw_fraction` (irrigation); `other.gw_fraction` (per other sector) | none | 0.0 | share of the demand taken from groundwater |
| other sectors | `other` with `demand_mm_per_day` | mm per day | no other sector | demand of municipal, energy, manufacturing and livestock use |
| consumption fraction | `other.consumption` (per other sector) | none | 0.2 | share of the delivered water (the withdrawal less the conveyance loss) that is consumed |
| source stores | `river_store_m3`, `res_store_m3`, `gw_store_m3` | m3 | unlimited (1e30 m3 each) | water held by each source; with `groundwater: true`, `gw_store_m3` still caps the share asked of the wells (see Sources) |
| interval | `interval_days` | day | 1 | exchange interval |
| allocation | `allocation` | none | `priority` | `priority` or `proportional` |
| fallback | `fallback` | none | on | groundwater and surface water serve each other's shortfall |
| loss return | `loss_return` | none | `river` | `river` or `soil` |

The efficiency, conveyance loss, groundwater fraction and consumption defaults
are model options, not data: they are the same for every cell and every
sector. Set them for the region studied, as the example below does for the
first two; the sources in [Data sources](#data-sources) give values.

## Config block

```yaml
modules:
  vic:
    connector: vic
    global_param: path/to/global_param.txt
    core: 5.1.0
    snow_bands: mean
    window_days: 1
    exchange: day
    soil_add_mode: cap
  irrigation:
    connector: irrigation
    vic: {global_param: path/to/global_param.txt, core: 5.1.0, snow_bands: mean}
    irrigated_fraction: {file: path/to/irrigation.nc, var: irr_frac}
    gw_fraction: {file: path/to/irrigation.nc, var: gw_frac}
    efficiency: 0.7
    conveyance_loss: 0.1
    allocation: priority
    loss_return: river
connections:
- {from: vic.soil_moisture, to: irrigation.soil_moisture}
- {from: vic.soil_add_unmet, to: irrigation.soil_unmet}
- {from: irrigation.soil_add, to: vic.soil_add, lag: 1}
```

Add `groundwater: true` and the groundwater connections described under
[Sources](#sources) for pumping. For the season and rooting depth from the crop
connector, add `crop.crop_active` to `irrigation.season` and `crop.root_depth`
to `irrigation.root_depth`.

## Outputs

| output | unit | meaning |
|---|---|---|
| `soil_add` | mm | irrigation delivered to VIC layer 0, mm over the cell |
| `demand` | m3 | water demand of all sectors this interval (diagnostic) |
| `unmet_demand` | m3 | demand no source could supply (diagnostic) |
| `gw_request` | m3 | groundwater withdrawn this interval (within `gw_store_m3`), asked of the wells (only with `groundwater: true`) |
| `gw_payable` | m3 | groundwater taken and not yet delivered by the wells (diagnostic, only with `groundwater: true`) |

The connector also writes its ledger terms per interval (see
[Ledger](#ledger)).

## Technical details

### Demand

VIC's soil moisture at the end of the interval (`vic.soil_moisture`, cell mean)
is compared with the critical point Wcr and the field capacity Wfc over the
rooted layers. Demand arises in the irrigated fraction of the cell
(`irrigated_tiles` or `irrigated_fraction`) inside the growing season. The
season is a day-of-year window (`season` with `start_doy` and `end_doy`), or it
comes from the [crop connector](crop.md): `crop.crop_active` linked to
`irrigation.season`. The rooted layers are those with roots in the irrigated
tiles; `crop.root_depth` linked to `irrigation.root_depth` adds the layers
whose top lies above the crop's rooting depth. Wcr and Wfc are set as
described below. The other sectors (municipal, energy, manufacturing,
livestock) are given through `other` as demand arrays (`demand_mm_per_day`), each with a
consumption fraction, a conveyance loss and a groundwater fraction
(`other.consumption`, `other.conveyance_loss`, `other.gw_fraction`; defaults
0.2, 0.1 and 0.0, see [Inputs](#inputs)).

Wcr, in mm, comes from the first of these that exists:

1. `wcr_fract` in the connector's configuration, a fraction of the layer's
   maximum moisture (one number, or one per layer).
2. `Wcr_FRACT` of the case's parameter file, times the layer's maximum
   moisture.
3. The critical moisture the case's soil carries (`w_crit_mm`, in mm), when it
   has one.
4. A placeholder, 0.35 of the layer's maximum moisture. The run log then says
   once, at initialisation, `irrigation: PLACEHOLDER critical moisture (0.35 of
   max_moist)`. The demand rests on a number that is not data; give `wcr_fract`
   or a parameter file with `Wcr_FRACT` for real demand.

A case without a parameter table goes on to the next source. A parameter table
that is there but fails to read, or whose `Wcr_FRACT` has a shape that does not
match the soil (cells by layers, or layers by cells), stops the run with an
error; it is not replaced by the next source. Wfc is `wfc_fract` times the layer's maximum
moisture when given, else Wcr / 0.7 (VIC has Wcr = 0.7 Wfc).

### Allocation

The demand is split between groundwater, reservoir and river and served by
sector in priority order (municipal, energy, manufacturing, livestock,
irrigation), never above what each source offers. What groundwater cannot serve
may be taken from surface water, and the other way round (`fallback`, on by
default). With `allocation: proportional` a shortfall is shared in proportion
to demand instead. Unmet demand is reported (`unmet_demand`).

### Delivery

The consumed irrigation water goes into VIC layer 0. `irrigation.soil_add` (mm
over the cell) is connected to `vic.soil_add` with `lag: 1`, so the water
computed for one day is added to VIC at the start of the next, as VIC-WUR adds
irrigation after `vic_run`. VIC is set to `exchange: day` and
`soil_add_mode: cap` (see [Connector API](../CONNECTOR_API.md)). The water is
added to the soil moisture state, not to precipitation, so it does not pass
interception or infiltration partitioning. What layer 0 cannot hold stays in a
leftover store. What VIC reports it could not take comes back as
`vic.soil_add_unmet`, linked to `irrigation.soil_unmet`, and is offered again.

### Returns

The conveyance and field losses of irrigation water go back to the river
(`loss_return: river`, the default) or to the soil (`loss_return: soil`). The
return flows of the other sectors go to the river, and their consumption leaves
as evapotranspiration.

### Sources

The river, reservoir and groundwater sources are stores held inside the
connector (`river_store_m3`, `res_store_m3`, `gw_store_m3`; unlimited by
default). The engine never takes more than a store holds, and returns to the
river are added to the river store.

The river and reservoir stores are not connected to the routing and reservoir
connectors, and the groundwater store is not connected to the groundwater
connector. What is taken from a store, whatever its size, depletes nothing
downstream; with `groundwater: true` the groundwater share is also requested of
the wells (below), and that request depletes the aquifer. The returns to the
river are booked in `Q_out` and do not enter the routing connector. The
irrigation connector has no output to the routing connector's
`withdrawal_request` yet, so it cannot draw on the routed river or on dams.
When a store size is left unset, the run says which sources are unlimited and
which options set them.

With `groundwater: true` the groundwater share is allocated from the
connector's groundwater store as without wells, and is also requested of the
[groundwater connector](groundwater.md) (`gw_request`) and paid for by what its
wells deliver one day later (`gw_pumped`, `lag: 1`), so the aquifer is depleted
by what the wells deliver. The share is not capped by the aquifer: what the
wells do not deliver stays in the payable store (`gw_payable`) and does not
reduce `soil_add`. A `gw_store_m3` that is given still caps the share: the
share asked of the wells is at most what that store holds, the store is
depleted by it and not refilled, and the demand the store cannot supply goes to
the reservoir and river sources when `fallback` is on (the default) and stays
unmet otherwise. Left unset, the store is 1e30 m3 and caps nothing, so nothing,
the aquifer included, caps the share, and the run lists groundwater among the
unlimited sources.
`configs/vic_groundwater_irrigation.yaml` is an example; it gives the aquifer
properties one value for the whole domain, not regional data.

### Ledger

The connector keeps its water balance per interval, in m3 over the domain:

| term | meaning |
|---|---|
| `I_ext` | withdrawals from the sources plus the water VIC hands back (`soil_unmet`) |
| `Q_out` | `soil_add` delivered to VIC plus returns to the river |
| `ET` | consumption of the other sectors |
| `dS` | change of the leftover store |

With `groundwater: true` the groundwater share enters `I_ext` when the wells
deliver it, and the water requested but not yet delivered (`gw_payable`) enters
`dS`. The balance closes in every interval and over the run. In every interval
`validate` checks that no source is asked for more than it holds, that no more
than the demand is delivered and that the withdrawals are finite (with
`groundwater: true`, also that the wells did not deliver more than was asked).
The ledger is described in [Water accounting](../WATER_ACCOUNTING.md).

### State and restart

The connector checkpoints the leftover store, the water-use ledger, the source
stores and the groundwater payable. The runtime writes and reads checkpoints
(`checkpoint:` in the [configuration file](../CONFIGURATION.md)). A run
restarted from a checkpoint equals the continuous run.

### Data sources

Published datasets for India:

* irrigated area by crop and month: MIRCA-OS (Kebede et al., 2024) and
  MIRCA2000 (Portmann et al., 2010);
* sector withdrawals: Huang et al. (2018), Zenodo
  [10.5281/zenodo.1209296](https://doi.org/10.5281/zenodo.1209296);
* irrigation efficiency: Frenken and Gillet (2012);
* consumption fractions: Shiklomanov (2000) and Goldstein and Smith (2002), as
  used in Droppers et al. (2020).

Check each dataset's licence before use. For the code licence see
[License and credits](../downloads/code.md#license-and-credits) and
`THIRD_PARTY_NOTICES.md`.

## Limitations

Limits that apply to the whole coupled system are in
[Limits of the coupled system](../coupled/overview.md#limits).

* The demand uses the cell-mean soil moisture, because VIC exports no per-tile
  moisture. The addition goes to layer 0 of every tile of the cell (mm over the
  cell), so a tile that is wetter than the cell mean can reach the layer
  capacity first; `soil_unmet` returns what VIC cannot add.
* No FROZEN_SOIL or snow bands: these are the limits of the VIC connector's
  `soil_add` input, which this connector uses ([Connector
  API](../CONNECTOR_API.md)).
* Paddy-rice saturated conductivity, remote withdrawals and non-renewable
  groundwater are not part of the lumped connector; they are in the VIC-WUR
  connectors ([VIC-WUR](vicwur.md)).
* The VIC-WUR paper and code differ on where the conveyance and field losses of
  irrigation water go: the paper returns them to the soil, the code through the
  river. The connector follows the code by default; `loss_return: soil`
  follows the paper.

## Verification status

Checked in the test suite against the VIC-WUR equations (engine) and VIC's
Stehekin sample (connector); not part of the VIC verification on the
Verification page. A test whose sample data is absent is skipped
([Testing](../development/testing.md)).

* `tests/test_wateruse.py` tests the engine: the demand flags, priority and
  proportional allocation, source limits, conservation with both `loss_return`
  options, checkpoint and restart, and withdrawal and injection on the step
  router.
* `tests/test_conn_agri.py` tests the connector on VIC's Stehekin sample:
  ledger closure and the engine's cumulative identities (demand = withdrawn +
  unmet), source limits, that the water irrigation sends is the water VIC
  receives, the return of `soil_unmet` to the leftover store, VIC-only cells
  unchanged, and restart equal to the continuous run. The crop connector's
  tests are in the same file.
* `tests/test_conn_critical_moisture.py` tests where Wcr comes from (the order
  above), that the placeholder is announced once and only when nothing else
  exists, and that a parameter table that fails to read or has the wrong shape
  stops the run. It uses a stub driver, so it needs no sample data.


## Next step

[Groundwater connector](groundwater.md)
