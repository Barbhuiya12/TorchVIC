"""The compiled-solver directory and library must be private to the user."""
import os
import stat

from torchvic.core import _cachedir


def test_build_dir_private(tmp_path, monkeypatch):
    monkeypatch.setattr(_cachedir.tempfile, 'gettempdir', lambda: str(tmp_path))
    d = _cachedir.build_dir('tv_t')
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700


def test_build_dir_rejects_open_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(_cachedir.tempfile, 'gettempdir', lambda: str(tmp_path))
    pre = tmp_path / ('tv_t_%d' % os.getuid())
    pre.mkdir()
    os.chmod(pre, 0o777)                    # as if another user made it
    d = _cachedir.build_dir('tv_t')
    assert d != str(pre)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700


def test_build_dir_rejects_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(_cachedir.tempfile, 'gettempdir', lambda: str(tmp_path))
    tgt = tmp_path / 'elsewhere'
    tgt.mkdir()
    os.symlink(tgt, tmp_path / ('tv_t_%d' % os.getuid()))
    assert _cachedir.build_dir('tv_t') != str(tmp_path / ('tv_t_%d' % os.getuid()))


def test_trusted_file(tmp_path):
    f = tmp_path / 'a.so'
    f.write_bytes(b'x')
    os.chmod(f, 0o755)
    assert _cachedir.trusted_file(str(f))
    os.chmod(f, 0o777)
    assert not _cachedir.trusted_file(str(f))
    assert not _cachedir.trusted_file(str(tmp_path / 'missing.so'))


def test_planted_library_not_loaded(tmp_path, monkeypatch):
    import hashlib
    import shutil
    import pytest
    from torchvic.core import newtc
    if shutil.which('gcc') is None:
        pytest.skip('no C compiler')
    monkeypatch.setattr(_cachedir.tempfile, 'gettempdir', lambda: str(tmp_path))
    pre = tmp_path / ('torchvic_newtc_%d' % os.getuid())
    pre.mkdir()
    os.chmod(pre, 0o777)
    tag = hashlib.md5(newtc._SRC.encode()).hexdigest()[:10]
    planted = pre / ('newtc_%s.so' % tag)
    planted.write_bytes(b'not a library')
    monkeypatch.setattr(newtc, '_lib', None)
    lib = newtc._load()
    assert lib is not False                 # built afresh, planted file unused
    assert planted.read_bytes() == b'not a library'


def test_umask_002_library_reused_without_gcc(tmp_path, monkeypatch):
    import shutil
    import subprocess
    import pytest
    from torchvic.core import newtc
    if shutil.which('gcc') is None:
        pytest.skip('no C compiler')
    monkeypatch.setattr(_cachedir.tempfile, 'gettempdir', lambda: str(tmp_path))
    old = os.umask(0o002)
    try:
        monkeypatch.setattr(newtc, '_lib', None)
        assert newtc._load() is not False
        d = _cachedir.build_dir('torchvic_newtc')
        names = os.listdir(d)
        assert [n for n in names if n.endswith('.so')]
        assert not [n for n in names if n.endswith('.c')]   # source removed
        so = os.path.join(d, [n for n in names if n.endswith('.so')][0])
        assert stat.S_IMODE(os.stat(so).st_mode) == 0o755
        assert _cachedir.trusted_file(so)
        calls = []
        real = subprocess.run
        monkeypatch.setattr(subprocess, 'run',
                            lambda *a, **k: calls.append(a) or real(*a, **k))
        monkeypatch.setattr(newtc, '_lib', None)
        assert newtc._load() is not False
        assert calls == []                  # reused, gcc not called
    finally:
        os.umask(old)
