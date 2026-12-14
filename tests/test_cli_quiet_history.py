"""`torchvic run --quiet` still says that no history is written, on the
single-process path (cli._history_plan) and on the sharded one (`--gpus N`,
parallel.run.run_sharded). Both decide through history.result_dir_or_none."""
import argparse
import types

import pytest

from torchvic import cli
from torchvic.io import history
from torchvic.parallel import run as prun

MSG = ('RESULT_DIR ${UNSET_RESULTS_VAR}/out names an environment variable '
       'that is not set')


@pytest.fixture
def unusable_result_dir(monkeypatch):
    """Streams are declared; the RESULT_DIR that holds them cannot be used."""
    monkeypatch.setattr(history, 'parse_streams', lambda gp, log=None: ['s'])

    def bad(gp, out=None, log=None):
        raise ValueError(MSG)
    monkeypatch.setattr(history, 'resolve_result_dir', bad)


def _said(quiet):
    said = []
    return said, ((lambda *a: None) if quiet else said.append)


# the helper both paths call

def test_helper_quiet_reports_on_stderr_and_returns_none(unusable_result_dir,
                                                         capsys):
    said, log = _said(True)
    assert history.result_dir_or_none(None, None, log, quiet=True) is None
    cap = capsys.readouterr()
    assert cap.out == ''
    assert cap.err == 'history NOT written: %s\n' % MSG
    assert said == []


def test_helper_verbose_reports_once_through_the_log(unusable_result_dir,
                                                     capsys):
    said, log = _said(False)
    assert history.result_dir_or_none(None, None, log, quiet=False) is None
    assert said == ['history NOT written: %s' % MSG]
    cap = capsys.readouterr()
    assert cap.out == '' and cap.err == ''


def test_helper_returns_the_directory_and_says_nothing_when_usable(capsys):
    said, log = _said(True)
    assert history.result_dir_or_none(None, '/some/dir', log, quiet=True) \
        == '/some/dir'
    cap = capsys.readouterr()
    assert cap.out == '' and cap.err == '' and said == []


# the single-process path

def _plan(quiet):
    args = argparse.Namespace(no_history=False, output_global=None,
                              agg_convention='vic5', out=None, quiet=quiet)
    said, log = _said(quiet)
    got = cli._history_plan(types.SimpleNamespace(gp=None), args, log)
    return got, said


def test_quiet_run_still_reports_the_missing_history(unusable_result_dir,
                                                     capsys):
    got, said = _plan(quiet=True)
    assert got == ('vic5', [], None)
    err = capsys.readouterr().err
    assert 'history NOT written' in err and 'UNSET_RESULTS_VAR' in err


def test_verbose_run_reports_it_once_through_the_log(unusable_result_dir,
                                                     capsys):
    got, said = _plan(quiet=False)
    assert got == ('vic5', [], None)
    assert len(said) == 1 and 'history NOT written' in said[0]
    assert capsys.readouterr().err == ''


# the sharded path (`torchvic run --gpus N`)

class _Stop(Exception):
    """Raised where run_sharded would start its worker processes."""


def _sharded(tmp_path, monkeypatch, quiet):
    g = tmp_path / 'global.txt'
    g.write_text('DOMAIN %s\nOUTFILE fluxes\nRESULT_DIR ${UNSET_RESULTS_VAR}'
                 '/out\n' % (tmp_path / 'domain.nc'))

    def stop(n, device):
        raise _Stop
    monkeypatch.setattr(prun, 'devices_for', stop)
    # the run_cell check before the history decision reads the parameter
    # file and the domain; this test has neither and is about the history
    from torchvic import case as _case
    from torchvic.io import domain, params
    monkeypatch.setattr(params, 'check_run_cell', lambda *a, **k: None)
    monkeypatch.setattr(domain, 'ImageDomain', lambda *a, **k: None)
    monkeypatch.setattr(_case, '_fix_path', lambda p, log=None: p)
    args = argparse.Namespace(
        input=str(g), sample_data=str(tmp_path), gpus=2, device='cpu',
        no_history=False, output_global=None, agg_convention=None, out=None,
        quiet=quiet)
    said, log = _said(quiet)
    # reaching _Stop means the unusable RESULT_DIR did not end the run
    with pytest.raises(_Stop):
        prun.run_sharded(args, log=log)
    return said


def test_sharded_quiet_run_still_reports_the_missing_history(
        unusable_result_dir, tmp_path, monkeypatch, capsys):
    said = _sharded(tmp_path, monkeypatch, quiet=True)
    cap = capsys.readouterr()
    assert said == [] and cap.out == ''
    assert cap.err == 'history NOT written: %s\n' % MSG


def test_sharded_verbose_run_reports_it_once_through_the_log(
        unusable_result_dir, tmp_path, monkeypatch, capsys):
    said = _sharded(tmp_path, monkeypatch, quiet=False)
    assert said == ['history NOT written: %s' % MSG]
    cap = capsys.readouterr()
    assert cap.out == '' and cap.err == ''
