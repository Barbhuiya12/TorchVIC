"""The CO2 response of a coupled CropSyst run needs the run's own CO2; the connectors turn
it off when the weather lacks co2 and refuse it when asked for."""
import numpy as np
import pytest
import torch

from torchvic.crop.cropsyst import engine as cse
from torchvic.coupling.connectors.crop import CropConnector
from torchvic.coupling.connectors.vicwur_cropsyst import VicWurCropSystConnector

FOUR = dict(co2=410.0, delta=0.2, gamma=0.06, ra=0.002)
BASE = dict(tmax=[1.0], tmin=[0.0], srad=[100.0], rhmin=[50.0])


@pytest.mark.parametrize("cfg_in, w, want", [
    (dict(), BASE, False),
    (dict(co2_response=False), BASE, False),
    (dict(), dict(BASE, **FOUR), True),
    (dict(co2_response=True), dict(BASE, **FOUR), True),
    (dict(co2_response=False), dict(BASE, **FOUR), False),
])
def test_connector_cfg_settles_the_response(cfg_in, w, want):
    assert cse.connector_co2_cfg(cfg_in, w)["co2_response"] is want


def test_connector_cfg_refuses_the_response_without_inputs():
    with pytest.raises(cse.InputError, match="needs co2"):
        cse.connector_co2_cfg(dict(co2_response=True), BASE)
    with pytest.raises(cse.InputError, match="needs co2"):
        cse.connector_co2_cfg(dict(co2_response=True), dict(BASE, delta=0.2))


class _Stop(Exception):
    pass


def _capture(monkeypatch):
    got = {}

    def fake(cfg, wx, *a, **k):
        got["cfg"] = cfg
        raise _Stop

    monkeypatch.setattr(cse, "build_run", fake)
    return got


def _wur(cs, weather):
    cs = dict(tiles=[1], tile_cell=[0], **cs)
    c = VicWurCropSystConnector(cropsyst=cs, tile=[0], weather=weather, lat=[47.0], lon=[-117.0],
                                n_cells=1)
    c.dev = torch.device("cpu")
    return c


def _crop(cs, weather):
    c = CropConnector(backend="cropsyst", cropsyst=dict(cs), weather=weather, lat=[47.0], n_cells=1)
    c.device = torch.device("cpu")
    c.cs_cfg["lon"] = [-117.0]
    return c


@pytest.mark.parametrize("make", ["wur", "crop"])
@pytest.mark.parametrize("cs, extra, want", [
    (dict(), {}, False), (dict(co2_response=False), {}, False), (dict(), FOUR, True),
    (dict(), dict(co2=410.0), True), (dict(co2_response=False), FOUR, False)])
def test_connector_runs_the_engine_with_the_settled_response(monkeypatch, make, cs, extra, want):
    got = _capture(monkeypatch)
    w = dict(BASE, **extra, year=[2000], doy=[1])
    with pytest.raises(_Stop):
        if make == "wur":
            _wur(cs, w)._build()
        else:
            _crop(cs, w)._cs_initialize(type("C", (), {"device": torch.device("cpu")})())
    assert got["cfg"]["co2_response"] is want


@pytest.mark.parametrize("make", ["wur", "crop"])
def test_connector_refuses_the_response_without_inputs(monkeypatch, make):
    _capture(monkeypatch)
    w = dict(BASE, year=[2000], doy=[1])
    with pytest.raises(cse.InputError, match="needs co2"):
        if make == "wur":
            _wur(dict(co2_response=True), w)._build()
        else:
            _crop(dict(co2_response=True), w)._cs_initialize(
                type("C", (), {"device": torch.device("cpu")})())


def test_engine_warns_only_when_the_response_is_on_with_fixed_values():
    """The engine called directly keeps its fixed values and says so; co2_response false is silent."""
    import warnings
    with pytest.warns(UserWarning, match="no co2"):
        cse.warn_fixed_weather({}, BASE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cse.warn_fixed_weather(dict(co2_response=False), BASE)
        cse.warn_fixed_weather({}, dict(BASE, **FOUR))
        cse.warn_fixed_weather({}, dict(BASE, co2=410.0))


class _Co2Role:
    """A vicwur_co2 member: its Series of the run's CO2."""
    def __init__(self, spec):
        from torchvic.coupling.connectors.vicwur_common import Series
        self.f = Series(spec, "co2")
        self.dev = torch.device("cpu")


@pytest.mark.parametrize("spec, want", [
    (410.0, [[410.0, 410.0]] * 3),
    ({"series": [[400.0, 401.0], [402.0, 403.0], [404.0, 405.0]]},
     [[400.0, 401.0], [402.0, 403.0], [404.0, 405.0]]),
    ({"series": [400.0, 402.0, 404.0]}, [[400.0] * 2, [402.0] * 2, [404.0] * 2])])
def test_wur_forwards_the_co2_member_stream(monkeypatch, spec, want):
    """With a vicwur_co2 member and no co2 in the weather, the engine gets the member's CO2 of
    every day and the response stays on."""
    got = {}

    def fake(cfg, wx, *a, **k):
        got["cfg"], got["wx"] = cfg, wx
        raise _Stop

    monkeypatch.setattr(cse, "build_run", fake)
    w = dict(tmax=[1.0] * 3, tmin=[0.0] * 3, srad=[100.0] * 3, rhmin=[50.0] * 3,
             year=[2000] * 3, doy=[1, 2, 3])
    c = _wur({}, w)
    c.N = 2
    c.group = type("G", (), {"vic": None, "roles": {"co2": _Co2Role(spec)}})()
    with pytest.raises(_Stop):
        c._build()
    assert got["cfg"]["co2_response"] is True
    assert np.allclose(np.asarray(got["wx"]["co2"]), want)


def test_wur_weather_co2_wins_over_the_member(monkeypatch):
    got = _capture(monkeypatch)
    w = dict(BASE, co2=380.0, year=[2000], doy=[1])
    c = _wur({}, w)
    c.group = type("G", (), {"vic": None, "roles": {"co2": _Co2Role(410.0)}})()
    with pytest.raises(_Stop):
        c._build()
    assert got["cfg"]["co2_response"] is True
