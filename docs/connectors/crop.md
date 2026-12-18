# Crop connector

## What it does

The crop connector (`CropConnector`, registry name `crop`, source file `torchvic/coupling/connectors/crop.py`) runs the WOFOST 7.2 crop model on the cells of a VIC case, once a day. The model is `torchvic/crop/`, a PyTorch port of WOFOST 7.2 as implemented in PCSE (Python Crop Simulation Environment) 6.0.13; PCSE is the reference in the tests. The crop's daily water stress comes from VIC, and the connector returns leaf area index, rooting depth, development stage and yield. The `cropsyst` backend of the same connector is described in [CropSyst](cropsyst.md). The WOFOST-NPK crop of the VIC-WUR group is a different model, which differs from this one in several ways; see [How `vicwur_crop` differs from WOFOST 7.2](vicwur.md#how-vicwur_crop-differs-from-wofost-72). Example configuration: `configs/vic_crop.yaml`.

## When to use it

* Use it when you need crop growth (LAI, rooting depth, development stage, yield) on VIC cells, with VIC owning all water and energy.
* Use it when irrigation demand should follow a crop calendar (`crop_active`, `root_depth`); see [Irrigation](irrigation.md).
* Do not use it when you want the CropSyst engine; use the `cropsyst` backend of this connector, described in [CropSyst](cropsyst.md).
* Do not use it when you need the crop's LAI to change VIC's transpiration in the same run; the connector's `lai` output cannot feed the VIC connector directly (see [Links to other modules](#links-to-other-modules)).

## Inputs

Connection inputs (from other connectors, all on the VIC cell grid):

| input | file or variable | unit | meaning |
|---|---|---|---|
| `soil_moisture` | `vic.soil_moisture` | mm | VIC layer moisture, `[cell, layer]`; gives RFTRA from the soil water |
| `transp` | `vic.transp` | mm | VIC transpiration over the day; for `transp_pet` |
| `pet` | `vic.pet` | mm | VIC potential evaporation over the day; the reference evaporation, and for `transp_pet` |
| `rftra` | any connector output | 1 | RFTRA supplied directly |

Parameters and weather:

| input | file or variable | unit | meaning |
|---|---|---|---|
| crop parameters | `params_file` (JSON or YAML, relative to the configuration file) or `params` | WOFOST 7.2 units | one WOFOST 7.2 parameter set of names and values; `configs/crop_params_sbarley.json` (spring barley) is the example |
| crop variety | `torchvic.crop.load_wofost_crop_yaml(path, variety)` passed as `params` | WOFOST 7.2 units | a variety of the WOFOST crop parameter repository |
| air temperature | VIC case forcing, or `weather` `tmin`, `tmax` | degrees C | daily minimum and maximum |
| shortwave radiation | VIC case forcing, or `weather` `irrad` | J m-2 d-1 | daily mean shortwave radiation |
| precipitation | VIC case forcing, or `weather` `rain` | cm d-1 | used as rain |
| day of year | `weather` `doy` | day | with `weather` arrays |
| reference evaporation | VIC `pet`, or `weather` `et0` (`e0` and `es0` default to it) | cm d-1 | E0 = ES0 = ET0: WOFOST's open-water, bare-soil and reference-crop evaporation |
| latitude | VIC case, or `lat` | degrees | taken from the VIC case unless given |
| `start_day` | config | day | run day on which the crop starts; default 0 |
| `start_doy` | config | day of year | sows a fresh crop every year on this day |
| `rftra_from` | config | none | `auto` (default), `soil` or `transp_pet` |
| `height_table` | config | DVS, m | AFGEN table of DVS, as a flat list of DVS and height pairs; optional |

The `weather` arrays are each `[day, cell]` or `[day, 1]`. Without `et0`, VIC's `pet` is used.

## Config block

```yaml
modules:
  vic:
    connector: vic
    global_param: path/to/global_param.txt
    core: 5.1.0
    exchange: day
  crop:
    connector: crop
    global_param: path/to/global_param.txt
    core: 5.1.0
    params_file: crop_params_sbarley.json
    start_day: 0
    # start_doy: <day of year>        # optional: sow again every year
    # rftra_from: auto                # auto | soil | transp_pet
    # height_table: [<DVS>, <height m>, ...]
connections:
  - {from: vic.transp, to: crop.transp}
  - {from: vic.pet,    to: crop.pet}
  # for the soil-water factor:
  # - {from: vic.soil_moisture, to: crop.soil_moisture}
```

## Outputs

All outputs are states on the VIC cell grid.

| output | unit | meaning |
|---|---|---|
| `lai` | 1 | leaf, stem and pod area index |
| `root_depth` | m | rooting depth (WOFOST RD) |
| `dvs` | 1 | development stage |
| `yield` | kg ha-1 | weight of storage organs (TWSO) |
| `crop_active` | 1 | 1 while the crop stands (the irrigation season) |
| `rftra` | 1 | transpiration reduction used on the day |
| `crop_height` | m | `height_table` evaluated at DVS; only with `height_table`, because WOFOST 7.2 has no height |

## Technical details

### Process responsibility

VIC is responsible for all water and energy. The crop model is responsible for biomass, phenology, leaf area and roots, and computes no water balance of its own: WOFOST runs in `external` mode, where its soil-water module is replaced by a transpiration reduction factor (RFTRA) taken from VIC. There is no second soil bucket, so nothing is counted twice, and the water ledger is unchanged (ET stays VIC's).

| Quantity | Responsible model | Direction |
|---|---|---|
| Soil water, evaporation, transpiration | VIC | VIC to crop: RFTRA, potential evaporation |
| LAI, root depth, development stage, yield | crop | crop outputs |

Each day VIC is stepped first and the crop second (the example configuration runs VIC with `exchange: day`). VIC uses the crop's LAI only when it is fed back ([Links to other modules](#links-to-other-modules)).

### Sowing

One crop starts on the run day `start_day` (default 0); before that day `crop_active` is 0. `start_doy` sows a fresh crop every year on that day of the year: each sowing replaces the previous crop with a new one, and the first sowing is the first such day on or after `start_day`. `crop_active` is 1 while a crop is growing.

### RFTRA: the water-stress factor

RFTRA is WOFOST's TRA / TRAMX, actual over potential crop transpiration, which without oxygen stress is WOFOST's water-stress factor RFWS. With `vic.soil_moisture` linked (`rftra_from: soil`, or `auto`) the connector forms

```text
RFWS = (W - Wwp) / (Wcr - Wwp)    over the root zone [0, RD]
```

from VIC's layer moisture W (liquid plus ice, at the end of the day) and VIC's critical and wilting points Wcr and Wwp (`Wcr_FRACT` and `Wpwp_FRACT` times the layer's maximum moisture). The terms are summed over the layers, each layer weighted by the part of its thickness above the crop's rooting depth RD (the depth at the start of the day, the initial depth for a new crop), and RFWS is limited to [0, 1] (`CropConnector.rftra_soil`). It is 1 where the root zone has no range (Wcr = Wwp).

Other options:

* `rftra_from: transp_pet` uses `vic.transp / vic.pet` (limited to [0, 1], and 1 where `vic.pet` is zero). Kept for comparison only; not a stress factor, because VIC's OUT_PET is the potential evaporation of the whole cell (an unstressed canopy plus a bare-soil part with no surface resistance), while OUT_TRANSP_VEG is only the dry canopy's transpiration at the library LAI. With wet soil the ratio is therefore low, and it would stress a crop whose soil water is not limiting.
* a direct `rftra` input, which replaces both and takes precedence over `rftra_from`.

`rftra_from: auto`, the default, uses a direct `rftra` input if one is linked, otherwise the soil-water factor if `vic.soil_moisture` is linked, otherwise `transp_pet`. `configs/vic_crop.yaml` links `vic.transp` and `vic.pet` only, so it runs with `transp_pet`; also link `vic.soil_moisture` to `crop.soil_moisture` to use the soil-water factor.

### Weather

Weather comes from the VIC case's forcing (daily minimum and maximum air temperature, mean shortwave radiation, precipitation used as rain), with E0 = ES0 = ET0 = VIC's `pet`. Or give `weather` arrays, as listed under [Inputs](#inputs).

### Crop parameters

The crop parameters are one WOFOST 7.2 parameter set, given as `params_file` (a JSON or YAML file of parameter names and values, relative to the configuration file) or as `params`. A variety of the WOFOST crop parameter repository is read with `torchvic.crop.load_wofost_crop_yaml(path, variety)` and passed as `params`.

A sowing-start cell with `TSUMEM` <= 0 is refused with an error that names the parameter (such a set must start at emergence); an active photoperiod or vernalisation module must be given its parameters (`DLO`, `DLC`, `VERNSAT`, `VERNBASE`, `VERNDVS`, `VERNRTB`), which are no longer invented.

As in PCSE, a parameter set whose partitioning tables do not conserve dry matter is refused. Two checks apply, both as in PCSE.

* The initial pools must add up to `TDWI`: `TDWI - TAGP - TWRT` beyond 1e-4 kg/ha is a `PartitioningError` (in single precision the tolerance is not below 16 machine epsilons of `TDWI`, the rounding of the three products).
* On every day of a growing crop the net assimilate must be distributed in full: `|(1 - (FR + (FL + FS + FO)(1 - FR))) (GASS - MRES) / max(1e-4, GASS)| >= 1e-4` is a `CarbonBalanceError`. A crop that has not emerged yet and a day without net assimilate are not checked.

What the user sees depends on where the engine runs. In a coupled run the step is rejected: `run()` raises `StepRejected`, nothing is committed and the crop stays where it was; the guard errors are not what `run()` raises, so an `except PartitioningError` around it does not catch them.

* A partitioning error is raised in the step that starts the crop (the first step, or each sowing with `start_doy`). `StepRejected` carries the `PartitioningError` as its `__cause__` and in its message (`PartitioningError: Error in partitioning of initial biomass (TDWI)! cell ...`).
* The carbon balance is evaluated on the device, so that `compute` reads nothing from it on a GPU. `validate` returns it as a device flag, which the runtime reads in its one host copy of the step, with its other flags and the ledger terms. The message of `StepRejected` is `crop: Carbon flows not balanced on day N, cell i (k of n cells)`, then the checksum, GASS, MRES, the partitioning factors, DMI and CVF; no `CarbonBalanceError` is raised in this path, and `N` counts days from the crop's first step. With `ledger.check_every` above 1 and the ledger on (`ledger.enabled`, the default) the flags are read at the end of the window and a failure is a `CouplingError` instead (the window's steps are already committed), as for the connector's other flags; with the ledger off `check_every` has no effect and the step is rejected as above.

The stand-alone engine (`torchvic.crop.Wofost72`, `torchvic.crop.run.simulate`) raises `PartitioningError` and `CarbonBalanceError` itself, on the day PCSE does; the carbon balance is then read from the device on every day. Both messages name the first offending cell and the number of offending cells.

### Links to other modules

VIC reads a per-step LAI only from a vegetation history (`LAI_SRC FROM_VEGHIST` with `FORCING2`, see [Options](../OPTIONS.md)). The crop's LAI can reach VIC in one of two ways.

* **Same run.** The VIC connector has an optional `lai` input (`[cell, tile]`, the LAI of the next interval; only for cases with `LAI_SRC FROM_VEGHIST`, see [Connector API](../CONNECTOR_API.md#injection-points)). The crop connector exports one LAI per cell and this input takes one value per cell and tile, so the connector's `lai` output cannot feed it directly.
* **Two passes.** `write_veghist(case, lai_days, crop_tiles, prefix)` in `torchvic/coupling/connectors/crop.py` writes a daily LAI series, `[day, cell]` (for example the connector's `lai` series), on the given crop tiles as the vegetation-history files `<prefix><year>.nc`; the other tiles keep the parameter file's monthly LAI. A second VIC run with `LAI_SRC FROM_VEGHIST` and `FORCING2 <prefix>` then reads them.

Irrigation demand can follow the crop calendar: `crop.crop_active` to `irrigation.season` and `crop.root_depth` to `irrigation.root_depth` ([Irrigation](irrigation.md)); these connections are commented out in `configs/vic_crop.yaml`.

### State

Per cell, the state is that of the WOFOST engine: development stage and DVS, temperature sums, LAI with the leaf cohorts, the biomass pools (leaf, stem, root, storage organ), root depth, the days of emergence, anthesis and maturity, and whether the crop has finished; the connector adds the day counter. A checkpoint stores all of it. `compute` leaves the accepted state unchanged and `commit` installs the new state. Crop carbon is not part of the water ledger.

## Limitations

* Crop calendars and cultivar parameters are inputs and are used as given. No regional values are provided; they must be supplied by the user. For India, possible sources are the SAGE (Sacks et al., 2010) and MIRCA crop calendars, and the WOFOST crop parameter repository for parameters; check each licence.
* Both ways of feeding LAI to VIC are tested with a prescribed LAI, not with the LAI of the crop connector: the `lai` input with a stand-in source that exports LAI per tile, and `write_veghist` with a prescribed LAI series.
* `torchvic/crop/` is a port of PCSE 6.0.13, which is distributed under the EUPL-1.2; the port is distributed with TorchVIC under GPL-3.0-or-later, which the EUPL-1.2 appendix lists as compatible. The notice is `torchvic/crop/NOTICE_PCSE.txt`; see also [License and credits](../downloads/code.md#license-and-credits) and `THIRD_PARTY_NOTICES.md`. Cite de Wit et al. (2019) and van Diepen et al. (1989) ([References](../about/references.md)).
* The limits of the coupled system as a whole are listed under [Limits of the coupled system](../coupled/overview.md#limits).

## Verification status

Checked against the standalone engine and stored PCSE 6.0.13 reference output in the test suite; not part of the VIC verification on the Verification page.

* `tests/test_conn_agri.py` (needs VIC's Stehekin sample data, see [Testing](../development/testing.md)) checks that the coupled run equals the standalone engine given the same RFTRA series, bit for bit, on the CPU and on CUDA; that a run restarted from a checkpoint equals the continuous run; the `start_day` and `start_doy` sowing rules; that the crop connector leaves VIC's results unchanged and the module and coupled ledgers close; and that RFTRA from the soil water is WOFOST's water-stress factor over the root zone.
* `tests/test_coupling_vic.py` tests the `lai` input of the VIC connector with a stand-in LAI source.
* `tests/test_crop_guards.py` checks both guards against the day PCSE stops on (day 133 for the Winter_wheat_101 case) and the single-precision tolerance, that the stand-alone engine raises, and that in the coupled run the step is rejected as described under [Crop parameters](#crop-parameters), with no host read in `compute` and `validate` after the step that starts the crop (on a GPU: no synchronisation); the initial-biomass check in the step that starts the crop reads the host once per sowing.
* `tests/test_crop_pcse.py` compares the port with stored PCSE 6.0.13 reference output (development stage, LAI, biomass pools and rooting depth on every day, to a relative tolerance of 1e-9) and replays PCSE's water-limited crop from its stress series; PCSE itself is not needed, and the GPU comparison needs CUDA.


## Next step

[Irrigation](irrigation.md) for driving irrigation demand from the crop calendar.
