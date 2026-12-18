"""Photoperiod in the CropSyst run: the day length that reaches the phenology.

Crop_complete evaluates Photoperiodization::update with the land unit's Sun
(perform_op.cpp:493, thermal_time_common.cpp:95-130): the day length is a function of latitude and
day of year (Sun::calc_day_length_hours, common/weather/sun.cpp:114-140). The crop's start_day
runs before the land unit starts the day (VIC_land_unit_simulation.cpp:311-316), so on a run day
it reads the Sun as the previous day left it, and 12 h (the Sun constructor) on the first day.

Everything here is self-contained: the crop, rotation and management files are written to a
temporary directory.
"""
import datetime
import math
import os

import numpy as np
import pytest
import torch

from torchvic.crop.cropsyst import engine as cse
from torchvic.crop.cropsyst import phenology as ph

# --------------------------------------------------------------------------- fixture files

CROP_COMMON = """[crop]
model=crop
harvested_part=seed
C_species=C3
photosynthetic_pathway=C3
life_cycle=annual
stem_type=herbaceous
land_use=SMALL_GRAIN
season_dormancy_mode=single
canopy_growth=leaf_area_index_V5
linger=90
adjustment:count=0
grain_stress_period:count=0
[leaf]
senesces=true
clip_newest=true
max_LAI=6.0
fract_LAI_mature=0.80000001
initial_GAI=0.03
regrowth_GAI=0.05
specific_leaf_area=22.0
stem_leaf_partition=2.5
duration=1500.0
duration_stress_sensitivity=0.1
[transpiration]
ET_crop_coef=1.10000002
max_water_uptake=9.0
stomatal_closure_leaf_water_pot=-1200.0
wilt_leaf_water_pot=-1600.0
kc=0.5
[growth]
WUE_changes=false
TUE_equation=TUE_curve
RUE_basis=global_radiation
TUE_scaling_coef=0.55000001
TUE_scaling_coef_veg=0.44999999
TUE_at_1pKa_VPD=4.50000019
TUE_at_1pKa_VPD_veg=5.0
water_productivity=5.0
water_productivity_veg=5.0
RUE_global=1.39999998
RUE_PAR=2.80000019
biomass_transpiration_coef=4.75
biomass_transpiration_coef_veg=5.0
early_growth_limit_temp=0.0
min_tolerable_temp=0.0
max_tolerable_temp=40.0
low_threshold_limit_temp=10.0
high_threshold_limit_temp=30.0
LWP_reduces_canopy_expansion=-1000.0
LWP_stops_canopy_expansion=-1200.0
[morphology]
max_canopy_height=1.5
[harvest_index]
unstressed=0.47999999
flowering_sensitivity=0.0
translocation_max=0.34999999
filling_sensitivity=0.0
filling_duration=1
temperature_stress_sensitivity=1.0
adjust_HI=true
heat_extreme=true
[emergence]
model=thermal_time
a=20.0
b=80.0
seedling_leaf_area=1.0
mean_base_soil_water_pot=-1500.0
stdev_base_soil_water_pot=150.0
[canopy_cover]
CC_initial=0.01
CC_maximum=0.98000002
CC_mature_total=0.80000001
rel_TT_at_half_CC_max=0.5
[phenology]
maturity_significant=true
clipping_resets=false
emergence=60
flowering=920
peak_LAI=820
filling=1050
maturity=1720.0
water_stress_sensitivity=0.5
WUE_change=1000.0
senescence=1050.0
full_senescence=1720.0
tuber_init=1000
max_root_depth=820
rapid_fruit_growth=1300.0
resolution=hourly
base_temp=0.0
cutoff_temp=23.0
optimal_temp=26.0
maximum_temp=40.0
[root]
initial_depth=0.2
root_sensitivity_water_stress=0.30000001
max_root_depth=1.5
surface_root_density=3.0
root_density_distribution_curvature=0.01
root_length_per_unit_mass=300.0
root_length_at_emergence=2.0
root_shoot_emergence_ratio=2.0
root_shoot_full_ratio=0.1
"""

MANAGEMENT = """[management]
crop_management=true
harvest:count=1
[harvest:1]
operation_type=HARVEST
event_synchronization=after_normal_crop_growth_stage
event_offset=9
event_phenologic=maturity
enabled=true
terminate_crop=true
min_LAI=3.0
biomass_fate=harvest_once
harvest_amount_mode=crop_param
residue=85
dead=15
root_dead=100
root_loss=100
root_live=100
"""

ROTATION = """[rotation]
years=1
sowing:count=1
[sowing:1]
event_synchronization=relative_date
event_date=0060 (0/1/3 (relative date))
crop=../../Crop/Name/{crop}.crp
management=../../Management/Name/mgt.mgt
mode=min_temp_req
avg_temp=8.0
min_PAW=0.0
max_PAW=1.0
delay_after_precip=0
"""

NONE, LONG_DAY, SHORT_DAY = 9001, 9002, 9003
STOP, UNCONSTRAINED = 10.0, 16.0           # h: long-day crop; the short-day crop swaps them


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        f.write(text)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("photodb"))
    crops = {
        NONE: "[photoperiod]\nconsideration=none\nunconstrain=0.0\nstop=0.0\n",
        LONG_DAY: "[photoperiod]\nconsideration=long-day\nunconstrain=%.1f\nstop=%.1f\n"
                  % (UNCONSTRAINED, STOP),
        SHORT_DAY: "[photoperiod]\nconsideration=short-day\nunconstrain=%.1f\nstop=%.1f\n"
                   % (STOP, UNCONSTRAINED),
    }
    _write(os.path.join(root, "Management", "Name", "mgt.mgt"), MANAGEMENT)
    for code, photo in crops.items():
        name = "crop%d" % code
        _write(os.path.join(root, "Crop", "Name", name + ".crp"), CROP_COMMON + photo)
        _write(os.path.join(root, "Rotation", "Code", "%d.CS_rotation" % code),
               ROTATION.format(crop=name))
    return root


# --------------------------------------------------------------------------- run helpers

START = datetime.date(2005, 1, 1)
LAYERS = 17
SOIL = dict(thickness=[0.1] * LAYERS, quartz=[0.3] * LAYERS, clay=[0.2] * LAYERS)


def _calendar(n_day, start=START):
    days = [start + datetime.timedelta(days=k) for k in range(n_day)]
    return [d.year for d in days], [d.timetuple().tm_yday for d in days]


def _weather(doy):
    tm = np.array([14.0 + 11.0 * math.sin(2 * math.pi * (d - 110) / 365.0) for d in doy])
    n = len(doy)
    return dict(tmax=(tm + 6)[:, None], tmin=(tm - 6)[:, None], srad=np.full((n, 1), 230.0),
                rhmin=np.full((n, 1), 40.0), et_ref=np.full((n, 1), 3.0))


_CACHE = {}


def _first_days(db, code, lats, n_day=260):
    """{latitude: {stage code: first run day (1-based) of that growth stage}} for one crop code,
    one tile per latitude in a single run (the tiles are independent)."""
    key = (db, code, tuple(lats), n_day)
    if key in _CACHE:
        return _CACHE[key]
    n = len(lats)
    year, doy = _calendar(n_day)
    cfg = dict(db_dir=db, tiles=[code] * n, tile_cell=list(range(n)), soil=dict(SOIL), first_year=2005,
               lon=[-119.0] * n)
    w = {k: np.repeat(v, n, axis=1) for k, v in _weather(doy).items()}
    run = cse.build_run(cfg, w, np.array(lats), np.array([-119.0] * n), year, doy, n, "cpu")
    st, stage = run.state, []
    for _ in range(n_day):
        st, out = run.step(st, run.S.max_moist * 0.7, None, None, None, None)
        stage.append(out.stage.numpy().copy())
    stage = np.stack(stage)                                   # [n_day, n]
    res = {}
    for i, lat in enumerate(lats):
        col = stage[:, i]
        res[lat] = {s: int(np.argmax(col >= s)) + 1 for s in sorted(set(col.tolist()))}
    _CACHE[key] = res
    return res


def _reference_day_length(lat_deg, doy):
    """Sun::calc_day_length_hours written out with scalars (common/weather/sun.cpp:114-140)."""
    sin_dec = 0.3979 * math.sin(4.869 + 0.0172 * doy + 0.03345 * math.sin(6.224 + 0.0172 * doy))
    one_minus = 1.0 - sin_dec * sin_dec
    lat = lat_deg * math.pi / 180.0
    x = -math.sin(lat) * sin_dec / (math.cos(lat) * math.sqrt(one_minus))
    one_minus_x2 = 1.0 - x * x
    half = math.pi / 2 - math.atan(x / math.sqrt(one_minus_x2)) if one_minus_x2 > 0.0 else 0.0
    return half * 7.64                                    # rad_to_hours (corn/measure/measures.h:22)


# --------------------------------------------------------------------------- day length

def test_day_length_equals_the_reference_expression():
    lats = [-80.0, -60.0, -46.0, -23.5, 0.0, 5.0, 23.5, 46.0, 60.0, 65.0, 70.0, 80.0, 90.0]
    doys = list(range(1, 367))
    got = ph.day_length_hours(torch.tensor(lats, dtype=torch.float64)[:, None],
                              torch.tensor(doys, dtype=torch.float64)[None, :])
    want = [[_reference_day_length(la, d) for d in doys] for la in lats]
    assert np.abs(got.numpy() - np.array(want)).max() < 1e-12


def test_day_length_has_the_right_seasonal_shape():
    d = lambda lat, doy: float(ph.day_length_hours(torch.tensor(lat, dtype=torch.float64), doy))
    assert abs(d(0.0, 172) - 12.0) < 0.2 and abs(d(0.0, 355) - 12.0) < 0.2
    assert d(46.0, 172) > 15.0 > 9.5 > d(46.0, 355)       # long June days, short December days
    assert d(-46.0, 355) > 15.0 > 9.5 > d(-46.0, 172)     # the southern hemisphere is reversed
    assert d(60.0, 172) > d(46.0, 172) > d(5.0, 172)
    # the reference returns 0 h where the sun does not set as well as where it does not rise
    assert d(80.0, 172) == 0.0 and d(80.0, 355) == 0.0 and d(-80.0, 355) == 0.0


# --------------------------------------------------------------------------- the day tables

def test_day_tables_hold_the_previous_days_length_after_a_12_h_first_day():
    """The crop's start_day precedes Sun::update, so run day k sees day k-1's length and day 0 the
    constructor's 12 h; the year change uses the day of year of the row before."""
    year, doy = _calendar(6, datetime.date(2005, 12, 29))          # 363 364 365 1 2 3
    assert doy == [363, 364, 365, 1, 2, 3]
    n, lat, T = len(doy), [46.0, -33.0], 3
    zero = torch.zeros(n, T, dtype=torch.long)
    sow = (zero - 1, zero - 1, zero.clone(), torch.zeros(n, T, dtype=torch.float64))
    w = dict(tmax=np.full((n, 2), 20.0), tmin=np.full((n, 2), 8.0), srad=np.full((n, 2), 200.0),
             rhmin=np.full((n, 2), 40.0), et_ref=np.full((n, 2), 3.0))
    tab = cse.day_tables(w, sow, [0, 1, 1], np.array(lat), np.array([5.0, 150.0]), doy, "cpu")
    assert tab.day_length.shape == (n, T)
    got = tab.day_length.numpy()
    assert (got[0] == 12.0).all()
    for k in range(1, n):
        for t, cell in enumerate([0, 1, 1]):
            assert abs(got[k, t] - _reference_day_length(lat[cell], doy[k - 1])) < 1e-12, (k, t)
    assert tab.at(torch.tensor(2)).day_length.shape == (T,)


def _day_lengths_seen_by_the_phenology(db, monkeypatch, nitrogen, n_day=12, lats=(5.0, 60.0)):
    """[n_day, T] value of `day_length` on every call of phenology.step, one tile per latitude."""
    seen = []
    real = ph.step

    def spy(state, params, day, tmax, tmin, day_length=None, **kw):
        seen.append(None if day_length is None else torch.as_tensor(day_length).clone())
        return real(state, params, day, tmax, tmin, day_length=day_length, **kw)

    monkeypatch.setattr(ph, "step", spy)
    n = len(lats)
    year, doy = _calendar(n_day)
    soil = dict(SOIL)
    if nitrogen:
        soil.update(bulk_density_g_cm3=[1.3] * LAYERS, field_capacity=[0.30] * LAYERS,
                    wilting_point=[0.12] * LAYERS, saturation=[0.45] * LAYERS)
    cfg = dict(db_dir=db, tiles=[LONG_DAY] * n, tile_cell=list(range(n)), soil=soil, first_year=2005,
               lon=[-119.0] * n, nitrogen=nitrogen)
    w = {k: np.repeat(v, n, axis=1) for k, v in _weather(doy).items()}
    run = cse.build_run(cfg, w, np.array(lats), np.array([-119.0] * n), year, doy, n, "cpu")
    st = run.state
    soil_t = torch.full((n, LAYERS), 10.0, dtype=torch.float64) if nitrogen else None
    for _ in range(n_day):
        st, _out = run.step(st, run.S.max_moist * 0.7, None, None, soil_t, None)
    assert len(seen) == n_day and all(s is not None for s in seen)
    return torch.stack(seen).numpy(), doy


@pytest.mark.parametrize("nitrogen", [False, True])
def test_engine_hands_the_table_value_to_the_phenology(db, monkeypatch, nitrogen):
    """The value reaching phenology.step on every run day, per tile, is the table's row (the
    nitrogen-off and the nitrogen-on day step)."""
    got, doy = _day_lengths_seen_by_the_phenology(db, monkeypatch, nitrogen)
    assert (got[0] == 12.0).all()
    for k in range(1, got.shape[0]):
        assert abs(got[k, 0] - _reference_day_length(5.0, doy[k - 1])) < 1e-12
        assert abs(got[k, 1] - _reference_day_length(60.0, doy[k - 1])) < 1e-12
    assert abs(got[-1, 0] - got[-1, 1]) > 0.5               # the two latitudes differ in January


# --------------------------------------------------------------------------- the effect on development

LATS = (5.0, 46.0, 60.0)


def test_photoperiod_free_crop_develops_alike_at_every_latitude(db):
    res = _first_days(db, NONE, LATS)
    assert res[5.0] == res[46.0] == res[60.0]


def test_long_day_crop_flowers_earlier_where_the_days_are_long(db):
    """A long-day crop (stop 10 h, unconstrained 16 h): the factor is (L - 10) / 6 between the two,
    so development is fastest where the spring days are long. Before the day length was supplied
    the factor was that of 12 h everywhere and all latitudes flowered on the same day."""
    res = _first_days(db, LONG_DAY, LATS)
    flower = {lat: res[lat].get(7) for lat in LATS}
    free = _first_days(db, NONE, LATS)[46.0][7]
    assert all(v is not None for v in flower.values()), flower
    assert flower[60.0] < flower[46.0] < flower[5.0], flower
    assert flower[5.0] - flower[60.0] > 30, flower
    assert all(v >= free for v in flower.values()), (flower, free)


def test_short_day_crop_flowers_later_where_the_days_are_long(db):
    res = _first_days(db, SHORT_DAY, (5.0, 60.0))
    flower = {lat: res[lat].get(7) for lat in (5.0, 60.0)}
    assert flower[5.0] is not None and (flower[60.0] is None or flower[60.0] > flower[5.0]), flower
