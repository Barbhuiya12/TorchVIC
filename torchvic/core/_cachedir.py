"""Private build directory for the compiled CPU helpers.

The helpers are compiled once and loaded with ctypes, so the directory and the
library must belong to the running user and be closed to everyone else;
otherwise another local user could plant a library that is then executed.
"""
import os
import stat
import tempfile


def _safe(path, want_dir):
    st = os.lstat(path)
    if want_dir and not stat.S_ISDIR(st.st_mode):
        return False
    if not want_dir and not stat.S_ISREG(st.st_mode):
        return False
    return st.st_uid == os.getuid() and not (st.st_mode & 0o022)


def build_dir(name):
    """A directory owned by this user with mode 0700 for compiled code.
    A pre-existing one that fails the check is not used: a fresh private
    directory is made instead."""
    d = os.path.join(tempfile.gettempdir(), '%s_%d' % (name, os.getuid()))
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        if _safe(d, True):
            return d
    except OSError:
        pass
    return tempfile.mkdtemp(prefix=name + '_')


def trusted_file(path):
    """True if an existing library is a regular file owned by this user that
    nobody else can write."""
    try:
        return _safe(path, False)
    except OSError:
        return False


def publish(tmp_so, so, src=None):
    """Make a freshly built library the cached one: mode 0755 whatever the
    umask (so the trust check passes on the next load), moved into place
    atomically, and the C source it was built from removed."""
    try:
        os.chmod(tmp_so, 0o755)
        os.replace(tmp_so, so)
    finally:
        for f in (src, tmp_so):
            if f:
                try:
                    os.remove(f)
                except OSError:
                    pass
