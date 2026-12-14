"""The fastlaunch cache key must separate CUDA devices."""
import torch

from torchvic.model import fastlaunch


class _Fn:
    params = []


def test_key_depends_on_current_device(monkeypatch):
    fn = _Fn()
    fn._fl_params = []
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    k0 = fastlaunch._key(fn, [], {'num_warps': 4})
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
    k1 = fastlaunch._key(fn, [], {'num_warps': 4})
    assert k0 is not None and k1 is not None
    assert k0 != k1
