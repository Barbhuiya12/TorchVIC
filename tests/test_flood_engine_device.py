"""The flood engine runs its launches on the engine's own CUDA device.

A tensor operation follows the device of its operands, but a Triton launch,
a CUDA stream and a CUDA graph capture use the *current* device. An engine
on cuda:1 with cuda:0 current must therefore make cuda:1 current for the
whole interval and give the old current device back afterwards.

The first group needs no GPU: the CUDA device scope is replaced by a
recorder, so the device a step runs under is read off directly. The second
group (marked gpu, two GPUs) is the end-to-end check."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from torchvic.flood import FloodEngine    # noqa: E402

CUDA = torch.cuda.is_available()
TWO = CUDA and torch.cuda.device_count() >= 2


def _basin(n=24, dx=30.0):
    y, x = np.mgrid[0:n, 0:n]
    return 0.002 * x * dx + 0.2 * np.cos(y / 4.0), dx


class _Scope(object):
    """Stand-in for torch.cuda.device that keeps the stack of entered
    devices (the last one is the current device)."""
    stack = []

    def __init__(self, device):
        self.idx = torch.device(device).index

    def __enter__(self):
        _Scope.stack.append(self.idx)

    def __exit__(self, *exc):
        _Scope.stack.pop()
        return False


@pytest.fixture
def scope(monkeypatch):
    _Scope.stack = []
    monkeypatch.setattr(torch.cuda, 'device', _Scope)
    return _Scope


def _engine(monkeypatch, on):
    """A CPU engine that reports `on` as its launch device. (A CPU-only
    machine cannot hold a cuda:1 engine; the state stays on the CPU, the
    scope of the launches is what is under test.)"""
    z, dx = _basin()
    e = FloodEngine(z, dx, 0.03, free_edges={'E': 0.002}, device='cpu',
                    block=4)
    if on is not None:
        monkeypatch.setattr(FloodEngine, '_scope_device',
                            lambda self: torch.device(on), raising=False)
    return e


def test_every_step_runs_with_the_engine_device_current(monkeypatch, scope):
    e = _engine(monkeypatch, 'cuda:1')
    seen = []
    real = e._step

    def spy():
        seen.append(scope.stack[-1] if scope.stack else None)
        return real()
    e._step = spy
    out = e.run(60.0, rate=np.full((24, 24), 2e-5))
    assert out['ledger']['steps'] > 0 and seen
    assert set(seen) == {1}, 'steps ran with current device %s' % set(seen)
    assert scope.stack == [], 'the current device was not given back'


def test_the_device_is_given_back_when_a_step_fails(monkeypatch, scope):
    e = _engine(monkeypatch, 'cuda:1')

    def boom():
        assert scope.stack == [1]
        raise RuntimeError('step failed')
    e._step = boom
    with pytest.raises(RuntimeError, match='step failed'):
        e.run(60.0, rate=np.full((24, 24), 2e-5))
    assert scope.stack == []


def test_a_cpu_engine_never_touches_the_cuda_device(monkeypatch, scope):
    e = _engine(monkeypatch, None)

    def refuse(device):
        raise AssertionError('CPU engine entered a CUDA device scope')
    monkeypatch.setattr(torch.cuda, 'device', refuse)
    e.run(60.0, rate=np.full((24, 24), 2e-5))


@pytest.mark.gpu
@pytest.mark.skipif(not TWO, reason='needs two GPUs')
def test_engine_on_the_second_gpu_with_the_first_current():
    from test_flood_multigpu import make, drive, assert_same
    cur = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        e1 = make(['cuda:1'])
        assert e1.h.device == torch.device('cuda:1')
        o1 = drive(e1)
        assert torch.cuda.current_device() == 0
        e0 = make(['cuda:0'])
        o0 = drive(e0)
        assert e1.storage() > 0 and o1[-1]['ledger']['outflow'] > 0
        assert_same(e0, e1, o0, o1)
    finally:
        torch.cuda.set_device(cur)


@pytest.mark.gpu
@pytest.mark.skipif(not TWO, reason='needs two GPUs')
def test_cuda_without_an_index_is_the_device_current_at_construction():
    z, dx = _basin()
    cur = torch.cuda.current_device()
    try:
        torch.cuda.set_device(1)
        e = FloodEngine(z, dx, 0.03, free_edges={'E': 0.002}, device='cuda',
                        block=4)
        assert e.device == torch.device('cuda:1')
        torch.cuda.set_device(0)
        out = e.run(60.0, rate=np.full(z.shape, 2e-5))
        assert out['depth'].device == torch.device('cuda:1')
        assert torch.cuda.current_device() == 0
        assert abs(out['ledger']['rel_residual']) < 1e-13
    finally:
        torch.cuda.set_device(cur)
