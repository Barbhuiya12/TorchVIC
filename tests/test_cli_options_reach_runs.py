"""Command-line options of `torchvic run` reach the run, or are refused:
study files read --steps/--first-step/--daily/--no-energy/--sample-data,
`run --config` refuses options it does not use, and `--gpus N --exact-math`
puts the exact-math switch into the environment the workers inherit."""
import os

import pytest

from torchvic import cli, config


def _args(argv):
    return cli.build_parser().parse_args(argv)


def test_study_file_takes_command_line_overrides(tmp_path, monkeypatch):
    seen = {}

    def fake_load(gp, **kw):
        seen.update(kw)
        raise RuntimeError('stop')
    monkeypatch.setattr(config._case, 'load', fake_load)
    (tmp_path / 's.yaml').write_text('case:\n  global_param: g.txt\n'
                                     '  steps: 240\n')
    with pytest.raises(RuntimeError):
        config.load(str(tmp_path / 's.yaml'), device='cpu',
                    overrides=dict(steps=8, first_step=2, daily=True,
                                   no_energy=True, sample_data='/sd'))
    assert (seen['steps'], seen['first_step'], seen['daily'],
            seen['no_energy'], seen['sample_data']) == (8, 2, True, True,
                                                        '/sd')


def test_study_file_keeps_its_own_without_options(tmp_path, monkeypatch):
    seen = {}

    def fake_load(gp, **kw):
        seen.update(kw)
        raise RuntimeError('stop')
    monkeypatch.setattr(config._case, 'load', fake_load)
    (tmp_path / 's.yaml').write_text('case:\n  global_param: g.txt\n'
                                     '  steps: 240\n')
    with pytest.raises(RuntimeError):
        config.load(str(tmp_path / 's.yaml'), device='cpu')
    assert seen['steps'] == 240 and seen['sample_data'] is None


def test_run_config_refuses_unused_options():
    with pytest.raises(SystemExit) as e:
        cli.cmd_run_config(_args(['run', '--config', 'c.yaml', '--steps',
                                  '5', '--core', '5.0.1']))
    assert '--steps' in str(e.value) and '--core' in str(e.value)


def test_gpus_exact_math_sets_worker_environment(monkeypatch):
    from torchvic.core import xmath
    from torchvic.parallel import run as prun
    # restore the exact-math switch and its environment after the test
    monkeypatch.setattr(xmath, 'EXACT', False)
    monkeypatch.setenv('TORCHVIC_EXACT_MATH', '0')
    monkeypatch.setenv('ATEN_CPU_CAPABILITY', 'default')
    monkeypatch.setattr(prun, 'run_sharded', lambda a, log=None: [])
    cli.cmd_run(_args(['run', 'g.txt', '--gpus', '2', '--exact-math',
                       '--quiet']))
    assert xmath.EXACT
    assert os.environ['TORCHVIC_EXACT_MATH'] == '1'
    assert os.environ['ATEN_CPU_CAPABILITY'] == 'default'


def test_spawned_worker_inherits_exact_math(monkeypatch):
    """A fresh interpreter started after cmd_run (as the spawned shard
    workers are) has the exact-math switch on."""
    import subprocess
    import sys
    from torchvic.core import xmath
    from torchvic.parallel import run as prun
    monkeypatch.setattr(xmath, 'EXACT', False)
    monkeypatch.setenv('TORCHVIC_EXACT_MATH', '0')
    monkeypatch.setenv('ATEN_CPU_CAPABILITY', 'default')
    monkeypatch.setattr(prun, 'run_sharded', lambda a, log=None: [])
    cli.cmd_run(_args(['run', 'g.txt', '--gpus', '2', '--exact-math',
                       '--quiet']))
    out = subprocess.run(
        [sys.executable, '-c', 'from torchvic.core import xmath; '
         'print(xmath.EXACT)'], env=dict(os.environ), check=True,
        capture_output=True, text=True).stdout
    assert out.split()[-1] == 'True'


def test_gpus_progress_refused():
    with pytest.raises(SystemExit):
        cli.cmd_run(_args(['run', 'g.txt', '--gpus', '2', '--progress']))
