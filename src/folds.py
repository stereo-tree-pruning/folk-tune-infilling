"""Folds that keep versions of one melody together. usage: folds.py [n] [share] [write|links]
Two tunes are linked if they have the same tune-family base number, or if at least `share` of the interval n-grams of the shorter one also occur in the other (n-grams of repeated notes,
of plain scales and those that occur in more than 60 tunes are not counted). Connected components are assigned to ten folds, largest first, to the smallest fold.
links: save the pairs of linked tunes; exp.py train leaves out every tune that is linked to a tune that is analysed in the held-out fold."""
import sys, pickle, collections, numpy as np, os; from exp import PK
def main(n=8, share=.15, write=False, links=False):
    X = pickle.load(open(PK, 'rb')); I = collections.defaultdict(set); S = []
    for k, o in enumerate(X):
        d = np.diff(o['x']); s = set()
        for i in range(len(d) - n + 1):
            w = d[i:i + n]
            if len(set(w.tolist())) > 2: s.add(w.astype(np.int8).tobytes())
        S.append(s); [I[g].add(k) for g in s]
    P = list(range(len(X)))
    def find(a):
        while P[a] != a: P[a] = P[P[a]]; a = P[a]
        return a
    def join(a, b): a, b = find(a), find(b); P[max(a, b)] = min(a, b)
    B = {}; [join(k, B.setdefault(o['fam'].split('_')[0], k)) for k, o in enumerate(X) if o['fam']]; nf = len({find(k) for k in range(len(X))}); C = collections.Counter()
    for g, m in I.items():
        if 1 < len(m) <= 60: m = sorted(m); [C.update([(a, b)]) for i, a in enumerate(m) for b in m[i + 1:]]
    rare = [sum(len(I[g]) <= 60 for g in s) for s in S]; cross = 0
    for (a, b), c in C.items():
        if c >= 3 and c >= share * max(1, min(rare[a], rare[b])): cross += find(a) != find(b); join(a, b)
    if links: L = np.array([(a, b) for (a, b), c in C.items() if c >= 3 and c >= share * max(1, min(rare[a], rare[b]))]); np.save(os.path.join(os.path.dirname(PK), 'links.npy'), L); d = np.bincount(L.ravel(), minlength=len(X)); print(f'n {n} share {share}: {len(L)} links, tunes with a link {(d > 0).sum()}, median and largest number', np.median(d[d > 0]), d.max()); return
    G = collections.defaultdict(list); [G[find(k)].append(k) for k in range(len(X))]; z = np.array(sorted(map(len, G.values()), reverse=True)); print(f'n {n} share {share}: components from families {nf}, after melody links {len(G)}; joins {cross}; largest', z[:8], '; tunes in components of 2 or more', int(z[z > 1].sum()))
    if write:
        size = np.zeros(10, int)
        for r, m in sorted(G.items(), key=lambda t: (-len(t[1]), t[0])):
            f = int(size.argmin()); size[f] += len(m)
            for k in m: X[k]['fold'] = f
        pickle.dump(X, open(PK + '.new', 'wb')); os.replace(PK + '.new', PK); print('written; fold sizes', size)
if __name__ == '__main__': a = sys.argv[1:]; main(int(a[0]) if a else 8, float(a[1]) if len(a) > 1 else .15, 'write' in a, 'links' in a)
