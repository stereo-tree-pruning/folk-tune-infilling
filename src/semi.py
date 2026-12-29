"""Semi-synthetic families: real tunes as ancestors, real family sizes and rhythms, a known mechanism. usage: semi.py whole|past|near|half|quarter|run|k1|k3|k6 OUTDIR [rate]
Every family of 4 or more tunes is replaced: its most typical length tune is the root of a random binary tree with as many leaves (at most 12). On every branch a note changes with
probability rate; the new note is drawn from K(y - c) p(y | context), K(k) = exp(-|k| / 4), y != c, with context = the whole parent tune, the notes before it, nothing (frequency), or a
fair coin between whole and past (half), whole with probability 3/4 and past with 1/4 (quarter), or the notes before and the next 1, 3 or 6 notes (k1, k3, k6). run: like past, but after a change the singer goes on from the new note for a geometric number of notes (mean 2) before returning to the tune. The context model is the network of ANOTHER fold than the one used by the analysis. 2% of the notes are lost on every branch."""
import sys, os, pickle, shutil, glob, numpy as np, torch; from exp import W, PK, A, FOLDS; from model import Net
mode, out = sys.argv[1:3]; rate = float(sys.argv[3]) if len(sys.argv) > 3 else .04; D = 'cuda'; os.makedirs(out, exist_ok=True); g = np.random.default_rng(11); X = pickle.load(open(PK, 'rb')); G = {}; [G.setdefault(o['fam'], []).append(o) for o in X if o['fam']]
G = {f: T for f, T in sorted(G.items()) if len(T) >= 4}; u = np.bincount(np.concatenate([o['x'] for o in X]), minlength=A) + .5; u = np.log(u / u.sum()); KEEP = -np.abs(np.arange(A)[:, None] - np.arange(A)[None]) / 4.; K = KEEP.copy(); np.fill_diagonal(K, -1e9); nets = {}
def net(f):
    if f not in nets: n = Net(A, (8, 5, 4, 7), T=250, d=192, L=4, h=6, p=.15).to(D); n.load_state_dict(torch.load(os.path.join(W, f'net_{f}.pt'), weights_only=True)); nets[f] = n.eval()
    return nets[f]
@torch.no_grad()
def change(o, t, n, K=K):
    x = torch.tensor(o['x'], device=D); c = torch.tensor(o['c'], device=D); T = len(x); m = len(t); tt = torch.tensor(t, device=D); Y = x.repeat(m * A, 1); Y[torch.arange(m * A), tt.repeat_interleave(A)] = torch.arange(A, device=D).repeat(m); L = []
    if mode == 'near': q = np.tile(u, (m, 1))
    else:
        for k in range(0, len(Y), bs := max(64, 160000 // T)):
            y = Y[k:k + bs]
            with torch.autocast('cuda', torch.bfloat16): L.append(n(y, c.expand(len(y), -1, -1)).gather(-1, y[..., None])[..., 0].double())
        l = torch.cat(L).view(m, A, T); j = torch.arange(T, device=D); whole = (l * (j >= tt[:, None])[:, None]).sum(-1).log_softmax(-1).cpu().numpy(); past = l[torch.arange(m), :, tt].log_softmax(-1).cpu().numpy(); q = whole if mode == 'whole' else past if mode in ('past', 'run') else (l * ((j >= tt[:, None]) & (j <= tt[:, None] + int(mode[1:])))[:, None]).sum(-1).log_softmax(-1).cpu().numpy() if mode in ('k1', 'k3', 'k6') else np.where(g.random(m)[:, None] < (.75 if mode == 'quarter' else .5), whole, past)
    z = q + K[o['x'][t]] + g.gumbel(size=(m, A)); return z.argmax(1)
def child(o, n):
    x = o['x'].copy(); t = np.flatnonzero(g.random(len(x)) < rate)
    if len(t): x[t] = change(o, t, n)
    if mode == 'run' and len(t):
        go = set((t + 1).tolist())
        for i in range(1, len(x)):
            if i in go and g.random() < .5: x[i] = change(dict(o, x=x), np.array([i]), n, KEEP)[0]; go.add(i + 1)
    keep = g.random(len(x)) > .02; keep[0] = True; d = o['d'].copy()
    for i in np.flatnonzero(~keep): d[np.flatnonzero(keep[:i])[-1]] += d[i]
    return dict(o, x=x[keep], c=o['c'][keep], d=d[keep], on=o['on'][keep], ph=o['ph'][keep])
R = [o for o in X if o['fam'] not in G]; k = 0
for fam, T in G.items():
    n = net((T[0]['fold'] + 1) % FOLDS); L = np.array([len(o['x']) for o in T]); root = dict(T[int(np.abs(L - np.median(L)).argmin())]); leaves = [root]; N = min(12, len(T))
    while len(leaves) < N: i = g.integers(len(leaves)); p = leaves.pop(i); leaves += [child(p, n), child(p, n)]
    for i, o in enumerate(leaves): R.append(dict(o, id=f'{fam}_{i}', oral=T[i]['oral'], kind='semi')); k += 1
pickle.dump(R, open(os.path.join(out, 'tunes.pkl'), 'wb')); [shutil.copy(f, out) for f in glob.glob(os.path.join(W, 'net_*.pt'))]; print(mode, k, 'tunes in', len(G), 'families')
