"""STATENAME and INIT_STATE resolve like the other file names: environment
variables expanded, relative paths against the global file's directory."""
import os
import types
import datetime as dt

import pytest

import _paths                                               # noqa: F401
from torchvic.io import state_file as SF
from torchvic.io.global_param import GlobalParam


def _gp(tmp_path, text):
    g = tmp_path / 'g' / 'global.txt'
    g.parent.mkdir()
    g.write_text(text)
    return GlobalParam(str(g)), g.parent


def _case(gp):
    c = types.SimpleNamespace(gp=gp, model_steps=24, n_steps=48,
                              options=None)
    c.dates = [dt.datetime(2000, 1, 1) + dt.timedelta(hours=h)
               for h in range(48)]
    return c


def test_statename_relative_to_global_file(tmp_path, monkeypatch):
    gp, gdir = _gp(tmp_path, 'STATENAME states/state\nSTATEYEAR 2000\n'
                   'STATEMONTH 1\nSTATEDAY 2\n')
    other = tmp_path / 'other'
    other.mkdir()
    monkeypatch.chdir(other)
    path = SF.save_plan(_case(gp))[2]
    assert os.path.dirname(path) == str(gdir / 'states')


def test_statename_expands_variables(tmp_path, monkeypatch):
    monkeypatch.setenv('SDIR_X', str(tmp_path / 'sx'))
    gp, _ = _gp(tmp_path, 'STATENAME ${SDIR_X}/state\nSTATEYEAR 2000\n'
                'STATEMONTH 1\nSTATEDAY 2\n')
    path = SF.save_plan(_case(gp))[2]
    assert os.path.dirname(path) == str(tmp_path / 'sx')


def test_init_state_resolved_like_other_paths(tmp_path, monkeypatch):
    from torchvic import case as C
    monkeypatch.setenv('SDIR_X', str(tmp_path / 'sx'))
    gp, gdir = _gp(tmp_path, 'INIT_STATE ${SDIR_X}/s.nc\n')
    with pytest.raises(ValueError) as e:
        C.Case._init_state(types.SimpleNamespace(gp=gp))
    assert str(tmp_path / 'sx' / 's.nc') in str(e.value)
