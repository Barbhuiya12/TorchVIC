"""Remote water use with unequal source and receiver areas: in fixed mode the
volume taken from the source ring is the volume the receiver asks for."""
import pytest
import torch
from torchvic.coupling import TorchVIC, registry
from torchvic.vicwur import wateruse_remote as WR

f64 = torch.float64


def _run(exact):
    n, S = 2, 5
    area = torch.tensor([1.0e8, 0.8e8], dtype=f64)      # source 0, receiver 1
    dt, nsub, L = 86400.0, 1, 6
    R = L + nsub - 1
    b = WR.RemotePlan([0], [1], n).batches[0]
    st = WR.RemoteState(n)
    z = lambda: torch.zeros(n, S, dtype=f64)
    dsf = z()
    dsf[1, 4] = 5.0                                      # mm over the receiver
    loc = WR.LocalUse(z(), dsf, z(), z(), z(),
                      torch.full((n, S), 0.5, dtype=f64),
                      torch.ones(n, S, dtype=torch.bool))
    ring = torch.full((1, R), 100.0, dtype=f64)
    o = WR.remote_batch(b, st, loc, torch.zeros(n, dtype=f64), ring, area, dt,
                        nsub, L, torch.tensor([500.0], dtype=f64),
                        torch.tensor([100.0], dtype=f64), exact=exact)
    return o, st, area, dt


def test_fixed_takes_what_the_receiver_asks():
    o, st, area, dt = _run(False)
    asked = 5.0 / 1000 * area[1].item()
    assert abs(o['q_w'].item() * dt - asked) < 1e-6 * asked
    cons = st.consumed[1].sum().item() / 1000 * area[1].item()
    ret = o['q_r'].item() * dt
    assert abs(cons + ret - asked) < 1e-6 * asked        # nothing vanishes
    assert abs(o['consumed_cell'].item() / 1000 * area[0].item() - cons) \
        < 1e-6 * asked


def test_exact_keeps_the_area_ratio():
    o, st, area, dt = _run(True)
    asked = 5.0 / 1000 * area[1].item()
    assert abs(o['q_w'].item() * dt / asked - 1.25) < 1e-9


# ------------------------------------------------- several receivers, deficit
def _multi(exact):
    """One source (area 1e8) with receivers of area 0.8e8 and 1.6e8; the first
    receiver carries a deficit that the returned water repays."""
    n, S = 3, 5
    area = torch.tensor([1.0e8, 0.8e8, 1.6e8], dtype=f64)
    dt, nsub, L = 86400.0, 1, 6
    R = L + nsub - 1
    b = WR.RemotePlan([0, 0], [1, 2], n).batches[0]
    st = WR.RemoteState(n)
    z = lambda: torch.zeros(n, S, dtype=f64)
    dsf = z()
    dsf[1, 4], dsf[2, 4] = 5.0, 3.0
    loc = WR.LocalUse(z(), dsf, z(), z(), z(),
                      torch.full((n, S), 0.5, dtype=f64),
                      torch.ones(n, S, dtype=torch.bool))
    deficit = torch.tensor([0.0, 0.6, 0.0], dtype=f64)
    ring = torch.full((1, R), 100.0, dtype=f64)
    o = WR.remote_batch(b, st, loc, deficit.clone(), ring, area, dt, nsub, L,
                        torch.tensor([500.0], dtype=f64),
                        torch.tensor([100.0], dtype=f64), exact=exact)
    return o, st, area, dt, deficit


def test_fixed_several_receivers_and_deficit_payback_conserve_volume():
    o, st, area, dt, d0 = _multi(False)
    m3 = lambda mm, a: mm / 1000 * a
    asked = {1: m3(5.0, area[1].item()), 2: m3(3.0, area[2].item())}
    # the ring loses exactly what the two receivers ask for
    assert abs(o['q_w'].item() * dt - sum(asked.values())) \
        < 1e-6 * sum(asked.values())
    # per receiver: consumed + returned = taken (receiver books, receiver area)
    for e in (1, 2):
        cons = m3(st.consumed[e].sum().item(), area[e].item())
        ret = m3(st.returned_tmp[e].sum().item(), area[e].item())
        assert abs(cons + ret - asked[e]) < 1e-6 * asked[e]
    # the deficit repaid, in volume, plus the water back in the ring is the
    # volume returned by the receivers
    paid = m3((d0[1] - o['deficit'][1]).item(), area[1].item())
    assert paid > 0
    ret_all = sum(m3(st.returned_tmp[e].sum().item(), area[e].item())
                  for e in (1, 2))
    assert abs(paid + o['q_r'].item() * dt - ret_all) < 1e-6 * ret_all
    assert abs(m3(o['payback_cell'].item(), area[0].item()) - paid) \
        < 1e-6 * paid
    assert float(o['deficit'][2]) == 0.0 and float(o['deficit'][0]) == 0.0


def test_exact_several_receivers_keeps_the_c_area_mix():
    o, st, area, dt, d0 = _multi(True)
    asked = (5.0 / 1000 * area[1].item() + 3.0 / 1000 * area[2].item())
    assert abs(o['q_w'].item() * dt - asked) > 1e-3 * asked


# --------------------------------------------- connector wiring, fixed / exact
def _connector_run(exact):
    """The coupled run of the connector test with the receiver (cell 5) of a
    smaller area than its source and a deficit at the receiver. `exact` None
    leaves the option out (the connector default)."""
    import test_vicwur_connectors as TC
    seen = []
    real = WR.remote_batch

    def spy(b, st, loc, deficit, ring, area, dt, *a, **k):
        d0 = deficit.clone()
        o = real(b, st, loc, deficit, ring, area, dt, *a, **k)
        s, d = int(b.esrc[0]), int(b.edst[0])
        seen.append(dict(
            ring_m3=o['q_w'][0].item() * dt,
            got_m3=st.withdrawn_tmp[d].sum().item() / 1000 * area[d].item(),
            pay_ring_m3=o['payback_cell'][0].item() / 1000 * area[s].item(),
            pay_rcv_m3=(d0[d] - o['deficit'][d]).item() / 1000
            * area[d].item()))
        return o

    cfgs = TC.module_cfgs()
    cfgs['vicwur_routing']['area'] = [TC.AREA] * (TC.N - 1) \
        + [0.8 * TC.AREA]
    if exact is None:
        del cfgs['vicwur_wateruse_remote']['exact']
    else:
        cfgs['vicwur_wateruse_remote']['exact'] = exact
    win = TC.Window('cpu', TC.NAMES, 'tv21a')
    registry.register('tv21a_window', lambda **c: win, 'test', replace=True)
    mods = {'vic': dict(connector='tv21a_window')}
    for k, c in cfgs.items():
        mods[k] = dict(connector=k, **c)
    m = TorchVIC.from_dict(dict(run=dict(device='cpu', log=False),
                                modules=mods, connections=[]))
    WR.remote_batch = spy
    try:
        with torch.inference_mode():
            m.initialize()
            cn = m.runtime.connectors
            rt = cn['vicwur_routing'].router
            rt.deficit[int((rt.perm == 5).nonzero()[0, 0])] = 50.0
            nr = cn['vicwur_nonrenew']
            nr.load_state(nr.save_state())      # its ledger starts from it
            m.run()
            m.finalize(write=False)
    finally:
        WR.remote_batch = real
    return seen


def test_connector_default_takes_from_the_ring_what_the_receiver_gets():
    seen = [s for s in _connector_run(None) if s['ring_m3'] > 0]
    assert seen
    for s in seen:
        assert abs(s['ring_m3'] - s['got_m3']) <= 1e-9 * s['ring_m3']
    pay = [s for s in seen if s['pay_rcv_m3'] > 0]
    assert pay
    for s in pay:
        assert abs(s['pay_ring_m3'] - s['pay_rcv_m3']) \
            <= 1e-9 * s['pay_rcv_m3']


def test_connector_exact_keeps_the_area_ratio():
    seen = [s for s in _connector_run(True) if s['ring_m3'] > 0]
    assert seen
    assert any(abs(s['ring_m3'] / s['got_m3'] - 1.25) < 1e-9 for s in seen)
    pay = [s for s in seen if s['pay_rcv_m3'] > 0]
    assert pay
    assert all(abs(s['pay_ring_m3'] / s['pay_rcv_m3'] - 1.25) < 1e-9
               for s in pay)


def test_setup_passes_the_mode_to_the_remote_connector(tmp_path):
    import glob
    import os
    import _paths
    from torchvic.coupling.connectors import vicwur_setup as WS
    r1 = _paths.env_path(('TORCHVIC_VICWUR_R1_GRUNS', 'VICWUR_R1_GRUNS'),
                         'vicwur/gruns/R1')
    gp = os.path.join(r1, 'G7', 'global_W3.txt')
    if not os.path.exists(gp) or not glob.glob(
            os.path.join(r1, 'G7', 'W3', 'out', 'fluxes.*.nc')):
        pytest.skip('VIC-WUR reference run absent: ' + os.path.dirname(gp))
    c = WS.load_case(gp, str(tmp_path), steps=3)
    got = {}
    for mode in ('exact', 'fixed'):
        mods = WS.modules(gp, c, group='area_' + mode, mode=mode)
        got[mode] = mods['vicwur_wateruse_remote']['exact']
    assert got == {'exact': True, 'fixed': False}
