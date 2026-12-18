"""Every text file the package opens is read and written as UTF-8, not in
the locale's encoding: under a non-UTF-8 locale (a batch job without LANG, a
Windows code page) an input with a non-ASCII character would otherwise raise
UnicodeDecodeError or be written in another encoding."""
import ast
import os

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'torchvic')


def _mode(call):
    if len(call.args) > 1:
        a = call.args[1]
        return a.value if isinstance(a, ast.Constant) else None
    for k in call.keywords:
        if k.arg == 'mode':
            return k.value.value if isinstance(k.value, ast.Constant) else None
    return 'r'


def test_text_opens_name_utf8():
    bad = []
    for d, _, files in os.walk(PKG):
        for f in files:
            if not f.endswith('.py'):
                continue
            p = os.path.join(d, f)
            tree = ast.parse(open(p, encoding='utf-8').read(), p)
            for n in ast.walk(tree):
                if not isinstance(n, ast.Call):
                    continue
                fn = n.func
                text_open = isinstance(fn, ast.Name) and fn.id == 'open'
                path_io = (isinstance(fn, ast.Attribute)
                           and fn.attr in ('read_text', 'write_text'))
                if not (text_open or path_io):
                    continue
                if text_open:
                    m = _mode(n)
                    if m is None or 'b' in m:
                        continue
                if not any(k.arg == 'encoding' for k in n.keywords):
                    bad.append('%s:%d' % (os.path.relpath(p, PKG), n.lineno))
    assert not bad, bad
