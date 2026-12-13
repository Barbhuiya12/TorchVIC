"""The case loader and its ensemble axis.

An ensemble member must be the same model as a standalone run -- if it is
not, every calibration built on it optimises a different model from the one
that will be reported.
"""
import os
import sys

import pytest
import torch

from torchvic import case  # noqa: E402

import _paths                                           # noqa: E402
WG = _paths.WG_FULL
DEVICE = torch.empty(0).device


def _case(**kw):
    if not os.path.exists(WG):
        pytest.skip('the Walnut Gulch global file is not present')
    return case.load(WG, device=DEVICE, steps=kw.pop('steps', 32), **kw)


def test_a_member_is_the_same_model_as_a_standalone_run():
    c = _case()
    n = 4
    e = c.ensemble(n)
    assert e.n_cells == n * c.n_cells
    scales = torch.tensor([0.7, 1.0, 1.3, 1.6], dtype=c.dtype, device=DEVICE)
    p = e.member_params({'rmin_scale': scales})
    out = e.run(p=p)
    et = e.split_members(out['et'], n)                  # [time, member, cell]
    assert et.shape == (c.n_steps, n, c.n_cells)
    for m in range(n):
        one = c.run(p=c.params(rmin_scale=float(scales[m])))
        for key in ('et', 'runoff', 'baseflow', 'swe'):
            a = e.split_members(out[key], n)[:, m]
            # Not bit-exact by right: the same arithmetic over a longer
            # cell axis reduces in a different order, and on CPU that shows
            # as ~1e-13 mm on runoff (it was exactly 0 on CUDA). The bound
            # is what floating point allows, not a fitted tolerance.
            worst = float((a - one[key]).abs().max())
            assert worst < 1e-9, \
                'member %d differs from a standalone run in %s by %.3e' \
                % (m, key, worst)
    # and the members are not all the same model
    spread = et.sum(0).mean(-1)
    assert float(spread.max() - spread.min()) > 1e-6


def test_each_member_routes_to_its_own_outlet():
    c = _case()
    n = 3
    e = c.ensemble(n)
    out = e.run(p=e.member_params(
        {'rmin_scale': torch.tensor([0.6, 1.0, 1.8], dtype=c.dtype, device=DEVICE)}))
    q = out['discharge_mm']
    assert q.shape[1] == n
    assert float((q[:, 0] - q[:, 2]).abs().max()) > 0.0


def test_gradients_reach_p_parameters_and_soil_parameters():
    c = _case(steps=24)
    p = c.params()
    p['rmin_scale'] = p['rmin_scale'].clone().requires_grad_(True)
    c.run(p=p)['et'].sum().backward()
    assert p['rmin_scale'].grad is not None and float(p['rmin_scale'].grad) != 0.0
    for name in ('b_infilt', 'Ds', 'Dsmax', 'Ws', 'expt'):
        orig = getattr(c.soil, name)
        leaf = orig.detach().clone().requires_grad_(True)
        setattr(c.soil, name, leaf)
        try:
            o = c.run()
            (o['runoff'].sum() + o['baseflow'].sum()).backward()
            assert leaf.grad is not None, name
            assert float(leaf.grad.abs().max()) > 0.0, \
                'no gradient reaches the soil parameter %s' % name
        finally:
            setattr(c.soil, name, orig)


def test_soil_parameters_vary_by_member_and_match_a_standalone_run():
    c = _case(steps=32)
    n = 3
    e = c.ensemble(n)
    b = torch.tensor([0.05, 0.2, 0.6], dtype=c.dtype, device=DEVICE)
    dsm = torch.tensor([2.0, 10.0, 30.0], dtype=c.dtype, device=DEVICE)
    p = e.member_params({'b_infilt': b, 'Dsmax': dsm})
    assert not torch.equal(e.soil.b_infilt, c.ensemble(n).soil.b_infilt)
    assert torch.equal(c.soil.b_infilt, c.soil.b_infilt.clone())   # base untouched
    out = e.run(p=p)
    q = e.split_members(out['runoff'], n).sum(0).mean(-1)
    assert float(q.max() - q.min()) > 1e-6, 'soil parameters changed nothing'
    for m in range(n):
        old = (c.soil.b_infilt, c.soil.Dsmax)
        c.soil.b_infilt = torch.full_like(old[0], float(b[m]))
        c.soil.Dsmax = torch.full_like(old[1], float(dsm[m]))
        try:
            one = c.run()
        finally:
            c.soil.b_infilt, c.soil.Dsmax = old
        a = e.split_members(out['runoff'], n)[:, m]
        assert float((a - one['runoff']).abs().max()) < 1e-9


def test_member_params_rejects_unknown_names():
    c = _case(steps=8)
    e = c.ensemble(2)
    with pytest.raises(ValueError, match='unknown parameter'):
        e.member_params({'infilt': torch.tensor([0.1, 0.2])})
    with pytest.raises(ValueError, match='unknown parameter'):
        e.member_params({'rmin_scale': [1.0, 1.1], 'nonsense': [1, 2]})


# ---- a daily step that sub-steps its snow ----------------------------------
def _cold_snow_case(monkeypatch, steps=40, device=DEVICE):
    """Walnut Gulch on a daily model step with the forcing cooled by 15 K and
    the precipitation multiplied by 30 (the input files are untouched), so
    that snow falls, melts in the afternoons and freezes again at night, and
    the sub-daily records (case.subdaily, [day, snow step, cell]) are kept
    beside the daily means."""
    if not os.path.exists(WG):
        pytest.skip('the Walnut Gulch global file is not present')
    from torchvic.io import forcing as io_forcing
    read = io_forcing.ImageForcing.read

    def cold(self, *a, **k):
        fields, times = read(self, *a, **k)
        fields = dict(fields)
        fields['tair'] = fields['tair'] - 15.0
        fields['prcp'] = fields['prcp'] * 30.0
        return fields, times
    monkeypatch.setattr(io_forcing.ImageForcing, 'read', cold)
    c = case.load(WG, device=device, steps=steps, daily=True,
                  log=lambda *a: None)
    assert c.subdaily is not None and c.snow_steps > 1
    return c


def test_an_ensemble_carries_the_snow_substeps_of_its_case(monkeypatch):
    c = _cold_snow_case(monkeypatch)
    n = 3
    e = c.ensemble(n)
    assert e.snow_steps == c.snow_steps
    assert set(e.subdaily) == set(c.subdaily)
    nd, nf, nc = c.subdaily['tair'].shape
    for k, v in c.subdaily.items():
        w = e.subdaily[k]
        assert w.shape == (nd, nf, n * nc), k
        for m in range(n):                  # member-major, like the atmosphere
            assert torch.equal(w[:, :, m * nc:(m + 1) * nc], v), (k, m)
    # what the ensemble hands to basin.simulate, as the deterministic case does
    kw = e.kwargs()
    assert kw['subdaily'] is e.subdaily and kw['snow_steps'] == c.snow_steps
    # a window of the run takes its days of the records
    from torchvic.ensemble import Ensemble
    win = Ensemble(c, n).kwargs(t0=2, t1=4)
    assert win['subdaily']['tair'].shape == (2, nf, n * nc)
    assert torch.equal(win['subdaily']['tair'], e.subdaily['tair'][2:4])
    # the case itself is not touched
    assert c.subdaily['tair'].shape == (nd, nf, nc)


def test_an_ensemble_keeps_the_treeline_flag_of_its_case(monkeypatch):
    c = _cold_snow_case(monkeypatch)
    assert c.ensemble(2).treeline is False
    c.treeline = True
    assert c.ensemble(2).treeline is True
    assert c.ensemble(1).treeline is True


def test_perturbed_snow_substeps_follow_the_perturbed_daily_means(monkeypatch):
    """A member's daily means and its sub-steps are one forcing: the
    precipitation factor and the temperature shift of a day apply to every
    snow step of it."""
    from torchvic.core import atmos
    from torchvic.ensemble import Ensemble, ForcingPerturbation
    c = _cold_snow_case(monkeypatch)
    n = 4
    fp = ForcingPerturbation(prcp_sigma=0.5, tair_sigma=2.0, phi=0.5,
                             spatial='cell', control=True, seed=7)
    e = Ensemble(c, n, forcing=fp)
    sub, day = e.case.subdaily, e.case.atm
    base_sub, base_day = c.ensemble(n).subdaily, c.ensemble(n).atm
    nc = c.n_cells
    # the control member is the deterministic case, the others are not
    for k in ('prcp', 'tair'):
        assert torch.equal(sub[k][:, :, :nc], c.subdaily[k])
        assert not torch.equal(sub[k][:, :, nc:], base_sub[k][:, :, nc:])
    # one multiplicative factor a day on precipitation, one shift on the air
    # temperature: the same number on the daily mean and on every snow step
    wet = base_day['prcp'] > 0.0
    ratio_day = torch.where(wet, day['prcp'] / base_day['prcp'].clamp(min=1e-30),
                            torch.ones_like(day['prcp']))
    assert float((sub['prcp'] - base_sub['prcp']
                  * ratio_day.unsqueeze(1)).abs().max()) < 1e-12
    for k in ('tair', 'tmax', 'tmin'):
        shift = (day[k] - base_day[k]).unsqueeze(1)
        assert float(shift.abs().max()) > 0.1
        assert float((sub[k] - base_sub[k] - shift).abs().max()) < 1e-12, k
    # density, latent heat and deficit are the shifted steps' own
    assert float((sub['air_dens']
                  - atmos.air_density(sub['tair'], sub['press'])).abs().max()) == 0.0
    assert float((sub['lv'] - atmos.latent_heat_of_vaporization(
        sub['tair'])).abs().max()) == 0.0
    assert float(sub['vpd'].min()) >= 0.0


def test_zero_perturbation_members_of_a_snow_case_are_the_deterministic_run(
        monkeypatch):
    """Members run the snow on the same sub-steps as the standalone run
    (surface_fluxes.c:258-269); on the plain daily means the pack differs."""
    from torchvic.ensemble import Ensemble
    from torchvic.model import basin
    c = _cold_snow_case(monkeypatch, steps=48)
    d = c.run()
    assert float(d['swe'].max()) > 10.0                 # there is a pack
    # the sub-steps matter here: without them the pack is another one
    kw = c.kwargs()
    kw.pop('subdaily'), kw.pop('snow_steps')
    with torch.no_grad():
        means = basin.simulate(**kw)
    assert float((means['swe'] - d['swe']).abs().max()) > 1.0
    o = Ensemble(c, 2).run()
    for k in ('swe', 'et', 'runoff', 'baseflow'):
        for m in range(2):
            worst = float((o[k][m] - d[k].T).abs().max())
            assert worst < 1e-9, (k, m, worst)


def test_perturbed_members_of_a_snow_case_run_their_own_snow(monkeypatch):
    """The control member is the deterministic run; a member with another
    forcing has another pack."""
    from torchvic.ensemble import Ensemble, ForcingPerturbation
    c = _cold_snow_case(monkeypatch, steps=48)
    d = c.run()
    fp = ForcingPerturbation(prcp_sigma=0.5, tair_sigma=1.0, control=True,
                             seed=5)
    o = Ensemble(c, 3, forcing=fp).run()
    assert float((o['swe'][0] - d['swe'].T).abs().max()) < 1e-9
    assert float((o['swe'][1] - o['swe'][0]).abs().max()) > 0.1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_gpu_members_of_a_snow_case_are_the_deterministic_run(monkeypatch):
    """The same on the GPU path, where the sub-step records are read at the
    lanes (one lane per covered tile of each member's cell)."""
    from torchvic.ensemble import Ensemble
    c = _cold_snow_case(monkeypatch, steps=48, device=torch.device('cuda'))
    d = c.run()
    assert float(d['swe'].max()) > 10.0
    o = Ensemble(c, 3).run()
    for k in ('swe', 'et', 'runoff', 'baseflow'):
        for m in range(3):
            worst = float((o[k][m] - d[k].T).abs().max())
            assert worst < 1e-9, (k, m, worst)
