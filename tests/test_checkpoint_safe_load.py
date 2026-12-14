"""A checkpoint is read without running code."""
import os

import pytest

torch = pytest.importorskip('torch')

from torchvic.coupling import CouplingError, TorchVIC     # noqa: E402


def _model(**kw):
    return TorchVIC.from_dict(dict(
        run=dict(device='cpu', log=False, duration_days=4),
        modules=dict(up=dict(connector='two_store', n=2, grid='g'),
                     down=dict(connector='two_store', n=2, grid='g',
                               precip=0.5)),
        connections=[{'from': 'up.outflow', 'to': 'down.inflow'}], **kw))


def test_a_checkpoint_round_trips(tmp_path):
    a = _model().initialize()
    a.run()
    b = _model().initialize()
    b.run(until=2 * 86400)
    ck = b.save_checkpoint(str(tmp_path / 'ck.pt'))
    r = _model().initialize()
    r.load_checkpoint(ck)
    r.run()
    for k in ('up', 'down'):
        assert torch.equal(a.connector(k).b, r.connector(k).b)


class _Evil(object):
    def __reduce__(self):
        return (os.system, ('touch %s' % os.environ['EVIL_MARK'],))


def test_a_checkpoint_with_a_pickled_call_is_refused(tmp_path, monkeypatch):
    mark = tmp_path / 'ran'
    monkeypatch.setenv('EVIL_MARK', str(mark))
    path = tmp_path / 'evil.pt'
    torch.save(dict(format='x', evil=_Evil()), str(path))
    m = _model().initialize()
    with pytest.raises(CouplingError, match='does not run code|cannot be read'):
        m.load_checkpoint(str(path))
    assert not mark.exists()
