"""Unpack only the text files that we need (kern, metadata, notices) from a downloaded archive. usage: unpack.py ARCHIVE EMPTY_DIR"""
import sys, os, tarfile, collections; a, d = sys.argv[1:3]; os.makedirs(d, exist_ok=True); assert not os.listdir(d), 'target is not empty'; C = collections.Counter(); n = 0
with tarfile.open(a, 'r|gz') as t:
    for m in t:
        e = os.path.splitext(m.name)[1].lower(); C[e if m.isfile() else 'other'] += 1; parts = m.name.replace('\\', '/').split('/')
        if m.isfile() and e in ('.krn', '.csv', '.txt') and '..' not in parts and not m.name.startswith('/') and ':' not in m.name and m.size < 50e6 and '/lyrics/' not in m.name:
            p = os.path.join(d, *[x for x in parts if x not in ('', '.')]); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(t.extractfile(m).read()); n += 1
print(n, 'files unpacked; archive holds', dict(C))
