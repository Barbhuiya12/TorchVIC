"""The metrics a run is reported with, and the study file that drives it."""
import os

import pytest
import torch

from torchvic import case, config, metrics  # noqa: E402

import _paths                                           # noqa: E402
WG = _paths.WG_FULL
D = torch.float64
CPU = torch.device('cpu')


def _series(n=120, seed=0):
    g = torch.Generator(device=CPU).manual_seed(seed)
    return 1.0 + 4.0 * torch.rand(n, generator=g, dtype=D, device=CPU)


@pytest.mark.parametrize('name', sorted(metrics.METRICS))
def test_every_metric_is_perfect_on_itself_and_worse_on_noise(name):
    obs = _series()
    g = torch.Generator(device=CPU).manual_seed(1)
    noisy = obs + 0.5 * torch.randn(obs.shape, generator=g, dtype=D, device=CPU)
    perfect = float(metrics.score(name, obs.clone(), obs))
    assert abs(perfect - metrics.PERFECT[name]) < 1e-9, \
        '%s is %g on an exact match, not %g' % (name, perfect,
                                                metrics.PERFECT[name])
    # and worse on noise, in the direction the metric points
    worse = float(metrics.score(name, noisy, obs))
    orient = metrics.ORIENTATION[name]
    if orient > 0:
        assert worse < perfect - 1e-6
    elif orient < 0:
        assert worse > perfect + 1e-6
    else:
        assert abs(worse) > 1e-6


def test_kge_components_are_the_published_decomposition():
    """Gupta et al. (2009): KGE = 1 - sqrt((r-1)^2+(a-1)^2+(b-1)^2)."""
    obs = _series()
    sim = 1.3 * obs + 0.4
    k, comp = metrics.kge(sim, obs, components=True)
    r, a, b = float(comp['r']), float(comp['alpha']), float(comp['beta'])
    assert abs(r - 1.0) < 1e-9                       # an affine map: r = 1
    assert abs(a - 1.3) < 1e-9                       # sd ratio is the slope
    expect = 1.0 - ((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2) ** 0.5
    assert abs(float(k) - expect) < 1e-12
    # the 2012 variant differs when there is a bias in the mean
    assert abs(float(metrics.kge(sim, obs, variant='2012')) - float(k)) > 1e-6


def test_missing_observations_are_ignored_and_gradients_stay_finite():
    obs = _series()
    holed = obs.clone()
    holed[::7] = float('nan')
    sim = (obs * 1.1).requires_grad_(True)
    for name in sorted(metrics.METRICS):
        v = metrics.score(name, sim, holed)
        assert torch.isfinite(v).all(), name
    metrics.kge(sim, holed).backward()
    assert torch.isfinite(sim.grad).all()
    # dropping the same points by hand gives the same score
    keep = torch.isfinite(holed)
    assert abs(float(metrics.nse(sim.detach()[keep], obs[keep]))
               - float(metrics.nse(sim.detach(), holed))) < 1e-10


def _study_file(tmp_path):
    if not os.path.exists(WG):
        pytest.skip('the Walnut Gulch global file is not present')
    import numpy as np
    c = case.load(WG, device=CPU, steps=48)
    out = c.run()
    for name in ('runoff', 'baseflow'):
        np.savetxt(str(tmp_path / ('obs_%s.txt' % name)),
                   out[name].detach().mean(-1).cpu().numpy())
    text = """
case:
  global_param: %s
  device: cpu
  steps: 48
observations:
  runoff: {file: obs_runoff.txt}
  baseflow: {file: obs_baseflow.txt}
report:
  metrics: [nse, kge, rmse]
""" % os.path.abspath(WG)
    p = tmp_path / 'study.yaml'
    p.write_text(text)
    return str(p), out


def test_one_file_carries_the_data_and_the_observations(tmp_path):
    path, out = _study_file(tmp_path)
    st = config.load(path)
    assert st.case.n_steps == 48
    assert set(st.observations) == {'runoff', 'baseflow'}
    assert st.metrics == ['nse', 'kge', 'rmse']
    # observations made from the same run score as perfect
    rep = st.report(st.case.run())
    for var in ('runoff', 'baseflow'):
        assert abs(rep[var]['nse'] - 1.0) < 1e-9
        assert abs(rep[var]['rmse']) < 1e-9
    # and a different run does not
    other = dict(out)
    other['runoff'] = out['runoff'] * 1.5
    assert config.load(path).report(other)['runoff']['nse'] < 1.0 - 1e-6


def test_the_study_file_overrides_reach_the_case(tmp_path):
    path, _ = _study_file(tmp_path)
    st = config.load(path, dtype='float32', core='5.0.1')
    assert st.case.dtype == torch.float32
    assert st.case.atm['tair'].dtype == torch.float32
    assert st.case.core == '5.0.1'
    with pytest.raises(KeyError, match='metric'):
        bad = tmp_path / 'bad.yaml'
        bad.write_text(open(path, encoding='utf-8').read().replace('[nse, kge, rmse]',
                                                 '[nash]'))
        config.load(str(bad))


def test_a_series_with_no_finite_observation_scores_nan():
    """Nothing was compared with the simulation, so there is no score. The
    sums of squares of an empty comparison are both zero, which used to
    read as NSE 1 and MSE 0, a perfect score."""
    sim = torch.ones(5, 1, dtype=D)
    none = torch.full((5, 1), float('nan'), dtype=D)
    for name in sorted(metrics.METRICS):
        v = metrics.score(name, sim, none)
        assert torch.isnan(v).all(), '%s scored %s with no observation' \
            % (name, v.tolist())
    # an observation that is infinite is no observation either
    assert torch.isnan(metrics.nse(sim, torch.full_like(sim, float('inf')))).all()


def test_an_empty_column_is_nan_and_its_neighbour_is_still_scored():
    obs = torch.stack([_series(), _series(seed=2)], dim=1)
    sim = obs * 1.2
    obs[:, 1] = float('nan')
    for name in sorted(metrics.METRICS):
        v = metrics.score(name, sim, obs)
        assert v.shape == (2,)
        assert torch.isfinite(v[0]), name
        assert torch.isnan(v[1]), name
    # the empty column leaves the gradient of the scored one finite
    s = sim.clone().requires_grad_(True)
    metrics.kge(s, obs)[0].backward()
    assert torch.isfinite(s.grad).all()


def test_a_study_whose_observation_misses_the_run_window_reports_nan(tmp_path):
    path, _ = _study_file(tmp_path)
    (tmp_path / 'late.csv').write_text(
        'date,runoff\n2001-01-01,1.0\n2001-01-02,2.0\n2001-01-03,3.0\n')
    text = open(path, encoding='utf-8').read().replace(
        'runoff: {file: obs_runoff.txt}',
        'runoff: {file: late.csv, freq: daily}')
    p2 = tmp_path / 'late.yaml'
    p2.write_text(text)
    msgs = []
    with pytest.warns(UserWarning, match='no finite value'):
        st = config.load(str(p2), log=msgs.append)
    rep = st.report(st.case.run())
    assert all(v != v for v in rep['runoff'].values()), rep['runoff']
    # the observation that does overlap is still scored
    assert abs(rep['baseflow']['nse'] - 1.0) < 1e-9


def _edited(tmp_path, old, new):
    path, _ = _study_file(tmp_path)
    bad = tmp_path / 'edited.yaml'
    text = open(path, encoding='utf-8').read()
    assert old in text
    bad.write_text(text.replace(old, new, 1))
    return str(bad)


def test_a_misspelt_study_key_is_refused_not_ignored(tmp_path):
    path, _ = _study_file(tmp_path)
    for old, new in (('steps:', 'stpes:'), ('case:', 'cases:'),
                     ('metrics:', 'metric:')):
        with pytest.raises(KeyError, match='unknown key'):
            config.load(_edited(tmp_path, old, new))


def test_an_observation_cell_outside_the_case_is_refused_at_load(tmp_path):
    path, _ = _study_file(tmp_path)
    bad = tmp_path / 'cells.yaml'
    text = open(path, encoding='utf-8').read()
    bad.write_text(text.replace('{file: obs_runoff.txt}', '{file: obs_runoff.txt, cells: 9999}', 1))
    with pytest.raises(IndexError, match='outside'):
        config.load(str(bad))
