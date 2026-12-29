"""Second check of the parser: notes counted by a plain regular expression against kern.read. usage: check_count.py KRN_DIR"""
import sys, os, re, glob, collections; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kern
C = collections.Counter(); ex = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.krn'))):
    T = [l.split('\t')[0].split(' ')[0] for l in open(f, encoding='utf-8', errors='replace').read().split('\n') if l and l[0] not in '!*=']; n = sum(bool(re.search('[a-gA-G]', t)) and not re.search(r'[rqQ_\]]', t) for t in T); g = sum(bool(re.search('[qQ]', t)) for t in T); k = kern.read(f); k = len(k['notes']) if k else -1; C['files'] += 1; C['with grace notes'] += g > 0; C['same'] += n == k; C['notes'] += max(k, 0)
    if n != k: ex.append((os.path.basename(f), n, k))
print(dict(C), 'different', len(ex), ex[:8])
