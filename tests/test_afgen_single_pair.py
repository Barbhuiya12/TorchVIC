"""An AFGEN table with one (x, y) pair is a constant, as in PCSE."""
import torch

from torchvic.crop.afgen import Afgen, afgen_py


def test_single_pair_is_constant():
    v = torch.linspace(-1.0, 6.0, 15, dtype=torch.float64)
    for pair in ([0.0, 1.0], [3.0, 2.0]):
        out = Afgen.from_lists([pair], 'cpu')(v)
        assert torch.equal(out, torch.full_like(v, pair[1]))
        assert all(afgen_py(pair, float(x)) == pair[1] for x in v)


def test_single_pair_batched_and_expanded():
    v = torch.tensor([-2.0, 0.5, 9.0], dtype=torch.float64)
    a = Afgen.from_lists([[0.0, 1.0], [4.0, 2.0]], 'cpu')
    out = a.expand(torch.tensor([1, 0, 1]))(v)
    assert out.tolist() == [2.0, 1.0, 2.0]
