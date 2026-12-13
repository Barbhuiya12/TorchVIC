"""A mapping with three or more sources per target adds them in the CPU's
order on every device: run to run identical on a GPU, equal to the CPU."""
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling.managers import Mapping       # noqa: E402

CUDA = torch.cuda.is_available()


def _mapping(n_src=20000, n_tgt=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    tgt = torch.randint(0, n_tgt, (n_src,), generator=g)
    pairs = [(i, int(tgt[i]), 1.0) for i in range(n_src)]
    return Mapping('fan_in', 'a', 'b', pairs, n_src, n_tgt), g


def test_cpu_result_is_the_index_order_sum():
    m, g = _mapping()
    x = torch.rand(m.n_source, generator=g, dtype=torch.float64)
    ref = torch.zeros(m.n_target, dtype=torch.float64)
    for i in range(m.n_source):               # the order the CPU adds in
        ref[int(m.t[i])] += float(x[i] * m.f[i])
    assert torch.equal(m.volumes(x), ref)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason='needs CUDA')
def test_gpu_fan_in_is_reproducible_and_equals_the_cpu():
    m, g = _mapping()
    x = torch.rand(m.n_source, generator=g, dtype=torch.float64)
    xc = x.cuda()
    first = m.volumes(xc)
    for _ in range(20):
        assert torch.equal(m.volumes(xc), first)
    assert torch.equal(first.cpu(), m.volumes(x))
