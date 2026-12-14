"""The checkpoint's configuration digest tells arrays apart by content."""
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling.managers import config_digest        # noqa: E402


def _cfg(area):
    return dict(version=1, modules=dict(routing=dict(area=area, velocity=1.5)),
                connections=[])


def test_large_arrays_that_differ_in_the_middle_have_different_digests():
    a = np.full(5000, 3.0)
    b = a.copy()
    b[2500] = 4.0
    assert config_digest(_cfg(a)) != config_digest(_cfg(b))
    assert config_digest(_cfg(a)) == config_digest(_cfg(a.copy()))
    ta, tb = torch.as_tensor(a), torch.as_tensor(b)
    assert config_digest(_cfg(ta)) != config_digest(_cfg(tb))
    assert config_digest(_cfg(ta)) == config_digest(_cfg(torch.as_tensor(a)))


def test_dtype_and_shape_are_part_of_the_digest():
    a = np.zeros(6)
    assert config_digest(_cfg(a)) != config_digest(_cfg(a.astype(np.float32)))
    assert config_digest(_cfg(a)) != config_digest(_cfg(a.reshape(2, 3)))


def test_a_scalar_array_differs_from_a_one_element_array():
    """A 0-d array is a scalar (broadcast) and a (1,) array is per cell: they
    are different options, as is a (1, 1) array."""
    for make in (np.array, torch.tensor):
        digests = [config_digest(_cfg(make(v)))
                   for v in (3.0, [3.0], [[3.0]])]
        assert len(set(digests)) == 3
        assert digests[0] == config_digest(_cfg(make(3.0)))
        assert digests[1] == config_digest(_cfg(make([3.0])))
        assert digests[2] == config_digest(_cfg(make([[3.0]])))


def test_the_mask_of_a_masked_array_is_part_of_the_digest():
    a = np.ma.masked_array([1, 2, 3], [0, 1, 0])
    b = np.ma.masked_array([1, 2, 3], [0, 0, 0])
    c = np.ma.masked_array([1, 2, 3], [0, 1, 0])
    assert config_digest(_cfg(a)) != config_digest(_cfg(b))
    assert config_digest(_cfg(a)) == config_digest(_cfg(c))
    # no mask and an all-False mask are the same array
    assert config_digest(_cfg(b)) == config_digest(
        _cfg(np.ma.masked_array([1, 2, 3])))
    # the values are hashed too, not only the mask
    e = np.ma.masked_array([1, 2, 3], [0, 0, 0])
    f = np.ma.masked_array([1, 2, 4], [0, 0, 0])
    assert config_digest(_cfg(e)) != config_digest(_cfg(f))


def test_the_memory_layout_does_not_change_the_digest():
    base = np.arange(12.0).reshape(3, 4)
    strided = np.arange(24.0).reshape(3, 8)[:, ::2]
    assert not strided.flags['C_CONTIGUOUS']
    assert config_digest(_cfg(strided)) == config_digest(
        _cfg(np.ascontiguousarray(strided)))
    assert config_digest(_cfg(np.asfortranarray(base))) == config_digest(
        _cfg(base))
    t = torch.as_tensor(base).t()
    assert config_digest(_cfg(t)) == config_digest(
        _cfg(np.ascontiguousarray(base.T)))


def test_bfloat16_and_float8_tensors_are_hashed_by_value_and_dtype():
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, 2.0, 4.0], dtype=torch.bfloat16)
    assert config_digest(_cfg(a)) == config_digest(_cfg(a.clone()))
    assert config_digest(_cfg(a)) != config_digest(_cfg(b))
    assert config_digest(_cfg(a)) != config_digest(_cfg(a.float()))
    assert config_digest(_cfg(a)) != config_digest(_cfg(a.reshape(3, 1)))
    # two tensors that differ by one bfloat16 step in a large array
    big = torch.zeros(5000, dtype=torch.bfloat16)
    big2 = big.clone()
    big2[2500] = 1.0
    assert config_digest(_cfg(big)) != config_digest(_cfg(big2))
    f8 = getattr(torch, 'float8_e4m3fn', None)
    if f8 is not None:
        c = a.to(f8)
        d = b.to(f8)
        assert config_digest(_cfg(c)) == config_digest(_cfg(c.clone()))
        assert config_digest(_cfg(c)) != config_digest(_cfg(d))
        assert config_digest(_cfg(c)) != config_digest(_cfg(a))
        assert config_digest(_cfg(c)) != config_digest(_cfg(c.float()))


def test_conjugate_and_negative_views_are_resolved():
    z = torch.tensor([1 + 2j, 3 - 1j])
    c = z.conj()
    assert c.is_conj()
    assert config_digest(_cfg(c)) == config_digest(
        _cfg(torch.tensor([1 - 2j, 3 + 1j])))
    assert config_digest(_cfg(c)) != config_digest(_cfg(z))
    n = z.conj().imag
    assert n.is_neg()
    assert config_digest(_cfg(n)) == config_digest(
        _cfg(torch.tensor([-2.0, 1.0])))


def test_a_tensor_numpy_cannot_take_falls_back_to_the_printed_form():
    """Sparse and meta tensors have no numpy form: the digest uses str() of
    them, as 0.4.10 did for every tensor, and does not raise."""
    sp = torch.sparse_coo_tensor([[0], [1]], [1.0], (2, 2))
    sp2 = torch.sparse_coo_tensor([[1], [1]], [1.0], (2, 2))
    assert config_digest(_cfg(sp)) == config_digest(_cfg(sp.clone()))
    assert config_digest(_cfg(sp)) != config_digest(_cfg(sp2))
    old = hashlib.sha256(json.dumps(_cfg(sp), sort_keys=True,
                                    default=str).encode()).hexdigest()
    assert config_digest(_cfg(sp)) == old
    meta = torch.empty(3, device='meta')
    assert config_digest(_cfg(meta)) == config_digest(
        _cfg(torch.empty(3, device='meta')))


def test_every_torch_dtype_has_a_digest():
    """No tensor that 0.4.10 accepted (str() of it works) may make the digest
    raise: the digest is computed in the Runtime constructor, with or without
    a checkpoint."""
    import warnings
    seen = 0
    for name in dir(torch):
        d = getattr(torch, name)
        if not isinstance(d, torch.dtype):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                t = torch.zeros(2, dtype=d)
                str(t)
            except Exception:           # no constructor, or not printable
                continue                # (0.4.10 failed on these too)
            assert isinstance(config_digest(_cfg(t)), str), name
        seen += 1
    assert seen >= 10


def test_a_configuration_without_arrays_keeps_its_digest():
    cfg = _cfg([1.0, 2.0])
    want = hashlib.sha256(json.dumps(cfg, sort_keys=True,
                                     default=str).encode()).hexdigest()
    assert config_digest(cfg) == want


def test_a_small_array_differing_below_print_precision_has_another_digest():
    a = np.array([1.0, 2.0, 3.0])
    b = a + 1e-10
    assert str(a) == str(b)             # why str() could not tell them apart
    assert config_digest(_cfg(a)) != config_digest(_cfg(b))
    assert config_digest(_cfg(torch.as_tensor(a))) != config_digest(
        _cfg(torch.as_tensor(b)))


def test_an_array_of_any_size_changes_the_digest_of_the_old_formula():
    """A checkpoint written with the str() digest cannot be restored for a
    configuration with an array option, small or large."""
    for n in (3, 50, 5000):
        cfg = _cfg(np.arange(n, dtype=float))
        old = hashlib.sha256(json.dumps(cfg, sort_keys=True,
                                        default=str).encode()).hexdigest()
        assert config_digest(cfg) != old


def test_a_digest_mismatch_names_the_cause(tmp_path):
    from torchvic.coupling.managers import CheckpointManager
    from torchvic.coupling.spec import CouplingError
    path = str(tmp_path / 'c.pt')
    torch.save(dict(format='torchvic-coupling-checkpoint', version=1,
                    digest='0' * 64), path)
    with pytest.raises(CouplingError, match='array or tensor options'):
        CheckpointManager(config_digest(_cfg([1.0]))).load(path)
