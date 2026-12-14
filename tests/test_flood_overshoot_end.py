"""FloodEngine(end='overshoot'): the last step of an interval is taken whole
(LISFLOOD-FP's `while t < T`) on every backend, not only the torch one.

The Triton clock kernels used to clip the last step whatever `end` said, so
a CUDA run of the default backend booked less rain and inflow than the same
configuration on the CPU (up to one step of water per interval)."""
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

from torchvic.flood import FloodEngine

CUDA = torch.cuda.is_available()


def _engine(end, **kw):
    z = np.zeros((6, 8))
    return FloodEngine(z, 10.0, 0.03, free_edges={'E': 0.0}, device='cpu',
                       end=end, backend='torch', block=4, **kw)


def test_triton_first_step_follows_end():
    """TritonStepper.begin sets the interval's first step: clipped to the
    time left for end='clip', whole for end='overshoot'."""
    pytest.importorskip('triton')
    from torchvic.flood.triton_step import TritonStepper
    got = {}
    for end in ('clip', 'overshoot'):
        e = _engine(end)
        st = TritonStepper(e, compact=False)
        e.T.fill_(5.0)                      # an interval shorter than max_dt
        e.t_rel.zero_()
        st.begin()
        got[end] = float(st.dt[0])
    assert got['clip'] == 5.0
    assert got['overshoot'] == 10.0         # max_dt on a dry grid


def test_triton_first_step_after_the_end_is_zero():
    pytest.importorskip('triton')
    from torchvic.flood.triton_step import first_step
    d = torch.tensor(10.0, dtype=torch.float64)
    for clip in (True, False):
        for rem in (0.0, -3.0):
            r = torch.tensor(rem, dtype=torch.float64)
            assert float(first_step(d, r, clip)) <= 0.0
    assert float(first_step(d, torch.tensor(5.0, dtype=torch.float64),
                            False)) == 10.0


# The clock kernels in the Triton interpreter (TRITON_INTERPRET must be set
# before triton is imported, hence a fresh process). The interpreter of some
# Triton / NumPy pairs cannot take a 1-element array as a loop bound; the
# one-line patch below is for those, and the child exits with 77 when the
# clip case itself does not run, so the test skips instead of failing for
# a reason that has nothing to do with the clock. The clip case uses the
# kernels' default (no CLIP argument); only the overshoot case needs CLIP.
_CHILD = textwrap.dedent('''
    import json, sys
    import numpy as np
    import torch
    import triton.runtime.interpreter as I
    _orig = I._patch_lang_tensor
    def _patch(tensor):
        _orig(tensor)
        tensor.__index__ = lambda self: int(
            np.asarray(self.handle.data).reshape(-1)[0])
    I._patch_lang_tensor = _patch
    from torchvic.flood import triton_step as ts

    f64 = torch.float64

    def run(kind, T, **clip):
        ny = nx = 4
        b = {e: torch.zeros(4, dtype=f64) for e in 'WENS'}
        acc = torch.zeros(8, dtype=f64)
        acc[5] = acc[7] = float('inf')
        dt = torch.tensor([10.0], dtype=f64)
        t = torch.zeros((), dtype=f64)
        Tt = torch.tensor(T, dtype=f64)
        RP = torch.tensor([2.0, 0.0], dtype=f64)
        par = torch.tensor([10., 9.81, 1e-3, 10., 100., 0.7, 10., 10. / 3.],
                           dtype=f64)
        eacc = torch.zeros(1, dtype=f64)
        hm = torch.zeros(1, dtype=torch.int64)
        pm = torch.zeros(4, dtype=torch.int64)
        seq = []
        for _ in range(6):
            seq.append(float(dt[0]))
            if kind == 'k_clock':
                ts.k_clock[(1,)](b['W'], b['E'], b['N'], b['S'], hm, acc,
                                 dt, t, Tt, RP, par, eacc, ny, nx, F64=True,
                                 EDGE=False, BLOCK=16, **clip)
            else:
                ts.k_clock2[(1,)](b['W'], b['E'], b['N'], b['S'], pm, 4,
                                  acc, dt, t, Tt, RP, par, eacc, ny, nx,
                                  F64=True, EDGE=False, BLOCK=16, NPM=4,
                                  cnt_ptr=pm, CNT=False, FMA=False,
                                  PMS=False, **clip)
        return dict(dt=seq, t_end=float(t), rain=float(acc[0]),
                    steps=int(acc[4]))

    out = {}
    try:
        for kind in ('k_clock', 'k_clock2'):
            out[kind + '_clip'] = run(kind, 25.0)
    except Exception as ex:
        print('interpreter unusable: %r' % (ex,), file=sys.stderr)
        sys.exit(77)
    for kind in ('k_clock', 'k_clock2'):
        out[kind + '_overshoot'] = run(kind, 25.0, CLIP=False)
    print(json.dumps(out))
''')


def test_triton_clock_kernels_overshoot():
    pytest.importorskip('triton')
    env = dict(os.environ, TRITON_INTERPRET='1')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env['PYTHONPATH'] = os.pathsep.join(
        [root] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p])
    r = subprocess.run([sys.executable, '-c', _CHILD], env=env, cwd=root,
                       capture_output=True, text=True, timeout=600)
    if r.returncode == 77:
        pytest.skip(r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    for kind in ('k_clock', 'k_clock2'):
        c, o = out[kind + '_clip'], out[kind + '_overshoot']
        # T = 25 s, step 10 s: 10, 10, 5 (clipped) or 10, 10, 10 (whole)
        assert c['dt'][:4] == [10.0, 10.0, 5.0, 0.0]
        assert (c['t_end'], c['steps'], c['rain']) == (25.0, 3, 50.0)
        assert o['dt'][:4] == [10.0, 10.0, 10.0, 0.0]
        assert (o['t_end'], o['steps'], o['rain']) == (30.0, 3, 60.0)


# ---------------------------------------------------------------------------
# a CUDA run of the Triton backend against the CPU (torch) run
# ---------------------------------------------------------------------------
CFGS = [dict(), dict(triton_cfg=dict(fclock=True)),
        dict(triton_cfg=dict(fused=False)),
        dict(devices=['cuda:0', 'cuda:0'])]


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason='needs CUDA')
@pytest.mark.parametrize('cfg', CFGS, ids=['default', 'fclock', 'unfused',
                                           'multigpu'])
@pytest.mark.parametrize('end', ['overshoot', 'clip'])
def test_cuda_default_backend_follows_end(cfg, end):
    y, x = np.mgrid[0:12, 0:16]
    z = 0.002 * x * 10.0 + 0.05 * np.cos(y / 3.0)
    kw = dict(free_edges={'E': 1e-3}, inflow_points=[(5, 3)], max_dt=10.0,
              block=4)

    def run(**extra):
        e = FloodEngine(z, 10.0, 0.03, end=end, **kw, **extra)
        L = []
        for T in (25.0, 25.0, 7.0):
            L.append(e.run(T, runoff=np.full(z.shape, 0.5),
                           inflow=[40.0])['ledger'])
        return L

    cpu = run(device='cpu')
    gpu = run(device='cuda', backend='triton', **cfg)
    for a, b in zip(cpu, gpu):
        assert b['steps'] == a['steps']
        assert b['t_end'] == pytest.approx(a['t_end'], rel=1e-12)
        assert b['rain'] == pytest.approx(a['rain'], rel=1e-9)
        assert b['inflow'] == pytest.approx(a['inflow'], rel=1e-9)
    if end == 'overshoot':
        assert cpu[0]['t_end'] > 25.0       # the case does overshoot
    else:
        assert cpu[0]['t_end'] == 25.0
