"""Ensemble.members: an end-of-run store whose layer count equals the
number of member cells keeps its [member, cell, layer] reading."""
import types

import torch

import _paths                                           # noqa: E402,F401
from torchvic.ensemble import Ensemble                  # noqa: E402


def _ens(n, nc):
    e = Ensemble.__new__(Ensemble)
    e.n, e.nc = n, nc
    e.case = types.SimpleNamespace(batch=types.SimpleNamespace(n_outlets=n))
    return e


def test_end_of_run_store_with_square_shape():
    e = _ens(3, 1)
    sm = torch.tensor([[1., 2., 3.], [3., 4., 5.], [6., 7., 8.]])
    out = e.members(sm, name='soil_moisture')
    assert out.shape == (3, 1, 3)
    assert out[1, 0, 0] == 3.0


def test_per_tile_store_with_square_shape():
    e = _ens(3, 4)
    x = torch.arange(12 * 12 * 3, dtype=torch.float32).reshape(12, 12, 3)
    out = e.members(x, name='soil_moisture_tile')
    assert torch.equal(out, x.reshape(3, 4, 12, 3))


def test_time_first_output_unchanged():
    e = _ens(3, 1)
    x = torch.arange(9.).reshape(3, 3)
    assert torch.equal(e.members(x, name='et'), x.reshape(3, 3, 1).permute(1, 2, 0))
