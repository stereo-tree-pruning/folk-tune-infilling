"""Second and third networks: from right to left, and a two-sided network trained to fill gaps.   usage: infill.py train r|m FOLD [steps] | tables r|m FOLD [DIR] | fit DIR B [SAMPLES]
r: the causal transformer of model.py on reversed tunes. It gives p(y | notes after) directly and p(y | all other notes) by substitution.
m: the same transformer without the causal mask, trained on notes that are hidden at random (a share of 2% to 30% of the notes of a tune). It gives p(y | all other notes) directly.
Folds, training tunes, features, steps and learning rate are those of exp.py. DIR: folder of a simulated corpus of semi.py (default: the results folder).
fit: conditional logit of choice.py with these predictors, and ten-fold cross-validation over families. Fixed before the first run: predictor sets, samples (isolated, all, isolated without an inserted note) and two criteria: with the whole-tune probability of either new network the fit still exceeds that of the notes before, and the notes after keep a positive weight next to the notes before, above the interval of simulated singers who use only the notes before"""
import sys, os, json, glob, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import exp as E; from exp import W, A, PK; from model import Net, Block, nll, train as fit_; D = 'cuda' if torch.cuda.is_available() else 'cpu'; T = 250
class Fill(nn.Module):
    """two-sided transformer; x: notes, A = hidden, -1 = padding"""
    def __init__(s, d=192, L=4, h=6, p=.15):
        super().__init__(); s.e = nn.Embedding(A + 1, d); s.c = nn.ModuleList(nn.Embedding(n, d) for n in (8, 5, 4, 7)); s.pos = nn.Embedding(T, d); s.b = nn.ModuleList(Block(d, h, p) for _ in range(L)); s.n = nn.LayerNorm(d); s.f = nn.Linear(d, A); s.dr = nn.Dropout(p)
    def forward(s, x, c):
        z = s.e(x.clamp(min=0)) + s.pos.weight[:x.shape[1]]
        for k, m in enumerate(s.c): z = z + m(c[..., k])
        z = s.dr(z); on = (x >= 0)[:, None, None]
        for b in s.b:
            B, n, w = z.shape; q, k, v = b.q(b.n1(z)).view(B, n, 3, b.h, w // b.h).permute(2, 0, 3, 1, 4); a = F.scaled_dot_product_attention(q, k, v, attn_mask=on, dropout_p=b.p if b.training else 0.); z = z + b.o(a.transpose(1, 2).reshape(B, n, w)); z = z + b.m(b.n2(z))
        return F.log_softmax(s.f(s.n(z)).float(), -1)
def pad(B, rev=False):
    n = max(len(o['x']) for o in B); x = np.full((len(B), n), -1); c = np.zeros((len(B), n, 4), np.int64)
    for i, o in enumerate(B): s = slice(None, None, -1 if rev else 1); x[i, :len(o['x'])] = o['x'][s]; c[i, :len(o['x'])] = o['c'][s]
    return torch.tensor(x, dtype=torch.long, device=D), torch.tensor(c, device=D)
def split(fold):
    """training and validation tunes exactly as in exp.train"""
    X = pickle.load(open(PK, 'rb')); NF = {}; [NF.__setitem__(o['fam'], NF.get(o['fam'], 0) + 1) for o in X if o['fam']]; key = [o['fold'] == fold and NF.get(o['fam'], 0) >= 4 for o in X]; bad = {int(q) for l in np.load(os.path.join(W, 'links.npy')) for p, q in (l, l[::-1]) if key[p]}; tr = [o for i, o in enumerate(X) if o['fold'] != fold and i not in bad]; va = tr[::20]; tr = [o for i, o in enumerate(tr) if i % 20]; fams = {o['fam'] for o in va if o['fam']}; return [o for o in tr if o['fam'] not in fams], va
def hide(x, g, r=None): r = torch.rand(len(x), 1, device=D, generator=g) * .28 + .02 if r is None else r; return (torch.rand(x.shape, device=D, generator=g) < r) & (x >= 0)
def train(kind, fold, steps):
    sd = fold + dict(r=2000, m=3000)[kind]; torch.manual_seed(sd); g = np.random.default_rng(sd); tg = torch.Generator(D).manual_seed(sd); tr, va = split(fold); V = [pad(va[i:i + 64], kind == 'r') for i in range(0, len(va), 64)]; get = lambda: pad([tr[i] for i in g.integers(len(tr), size=64)], kind == 'r'); out = os.path.join(W, f'net_{fold}{kind}.pt')
    if kind == 'r':
        net = Net(A, (8, 5, 4, 7), T=T, d=192, L=4, h=6, p=.15).to(D)
        @torch.no_grad()
        def val(): net.eval(); r = [nll(net, *b) for b in V]; net.train(); return sum(l.sum().item() for l, _ in r) / sum(m.sum().item() for _, m in r)
        e = fit_(net, get, steps, 1e-3, steps // 10, val)
    else:
        import math; net = Fill().to(D); vg = torch.Generator(D).manual_seed(0); VM = [hide(x, vg, .1) for x, _ in V]; o = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05, betas=(.9, .95)); sc = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 200) * (.5 + .5 * math.cos(math.pi * i / steps))); best = (9e9, None); net.train()
        def loss(x, c, m):
            with torch.autocast('cuda', torch.bfloat16): l = net(x.masked_fill(m, A), c)
            return -(l.gather(-1, x.clamp(min=0)[..., None])[..., 0] * m).sum(), m.sum()
        for i in range(steps):
            x, c = get(); l, n = loss(x, c, hide(x, tg)); o.zero_grad(); (l / n.clamp(min=1)).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step()
            if (i + 1) % (steps // 10) == 0:
                net.eval()
                with torch.no_grad(): r = [loss(x, c, m) for (x, c), m in zip(V, VM)]
                net.train(); e = float(sum(a for a, _ in r) / sum(b for _, b in r)); print(i + 1, round(e, 4), flush=True)
                if e < best[0]: best = (e, {k: v.detach().clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1]); e = best[0]
    torch.save(net.state_dict(), out + '.tmp'); os.replace(out + '.tmp', out); print('fold', fold, kind, 'train', len(tr), 'val nll', round(e, 4), flush=True)
@torch.no_grad()
def tables(kind, fold, dir_):
    net = (Net(A, (8, 5, 4, 7), T=T, d=192, L=4, h=6, p=.15) if kind == 'r' else Fill()).to(D); net.load_state_dict(torch.load(os.path.join(W, f'net_{fold}{kind}.pt'), weights_only=True)); net.eval(); out = {}
    for i, o in enumerate(pickle.load(open(os.path.join(dir_, 'chg.pkl'), 'rb'))):
        if o['fold'] != fold or not len(o['t']): continue
        n = len(o['x']); t = torch.tensor(o['t'], device=D); m = len(t); x, c = pad([o], kind == 'r'); r = torch.arange(m, device=D); L = []
        if kind == 'm':
            Y = x.repeat(m, 1); Y[r, t] = A
            with torch.autocast('cuda', torch.bfloat16): out[i] = net(Y, c.expand(m, -1, -1))[r, t].cpu().numpy()[:, None]
            continue
        t = n - 1 - t; Y = x.repeat(m * A, 1); Y[torch.arange(m * A), t.repeat_interleave(A)] = torch.arange(A, device=D).repeat(m)
        for k in range(0, len(Y), bs := max(64, 160000 // n)):
            y = Y[k:k + bs]
            with torch.autocast('cuda', torch.bfloat16): l = net(y, c.expand(len(y), -1, -1))
            L.append(l.gather(-1, y[..., None])[..., 0].double())
        l = torch.cat(L).view(m, A, n); j = torch.arange(n, device=D); out[i] = torch.stack([l[r, :, t].log_softmax(-1), (l * (j >= t[:, None])[:, None]).sum(-1).log_softmax(-1)], 1).float().cpu().numpy()
    pickle.dump(out, open(os.path.join(dir_, f'inf{kind}_{fold}.pkl'), 'wb')); print(dir_, kind, fold, len(out), 'tunes', flush=True)
COL = ['past', 'whole', 'after', 'whole_r', 'fill']; SETS = {'past': ['past'], 'after': ['after'], 'past+after': ['past', 'after'], 'whole': ['whole'], 'whole_r': ['whole_r'], 'fill': ['fill'], 'whole|past': ['whole', 'past'], 'whole_r|past': ['whole_r', 'past'], 'fill|past': ['fill', 'past']}
def load(dir_):
    import choice as C; C.CP = next(f for f in (os.path.join(dir_, n) for n in ('chg_run.pkl', 'chg.pkl')) if os.path.exists(f)); C.W = dir_; d = C.data(); T_ = {k: {} for k in 'rm'}; [T_[k].update(pickle.load(open(f, 'rb'))) for k in 'rm' for f in glob.glob(os.path.join(dir_, f'inf{k}_[0-9].pkl'))]; O = pickle.load(open(C.CP, 'rb')); I = [i for i in range(len(O)) if len(O[i]['t'])]
    q = np.concatenate([np.concatenate([T_['r'][i], T_['m'][i]], 1) for i in I]).astype(float); q = np.logaddexp(q + np.log(.999), d['u'] + np.log(.001)); assert len(q) == len(d['y']); d['P'] = np.stack([d['q'][:, 0], d['q'][:, -1], q[:, 0], q[:, 1], q[:, 2]], 1); return d
def fit(dir_, B, only=None):
    import choice as C; d = load(dir_); out = {}; g = np.random.default_rng(0); iso = d['alone']; n = len(d['y'])
    for nm, s in dict(isolated=iso, all=np.ones(n, bool), iso_whole=iso & ~d['ins']).items():
        if only and nm not in only: continue
        if nm == 'iso_whole':
            g = np.random.default_rng(0)
            if s.sum() == iso.sum(): continue   # no information on inserted notes (simulated singers)
        y, c = d['y'][s], d['c'][s]; _, f = np.unique(d['fam'][s], return_inverse=True); m = f.max() + 1; n = len(y); base = np.broadcast_to(d['u'], (n, A)); iv = np.arange(A)[None] - c[:, None]; near = [(iv == k) * 1. for k in range(-C.IV, C.IV + 1) if k]; off = np.where(iv == 0, -1e9, 0.); r = dict(notes=n, fams=int(m)); fold = np.random.default_rng(5).permutation(m)[f] % 10; LL, CV = {}, {}
        for k, cols in {'none': [], **SETS}.items():
            X = np.stack([d['P'][s][:, COL.index(a)] for a in cols] + [base] + near, -1); p, _ = C.logit(X, off, y); lp = lambda X, p, o: (e := X @ p + o) - np.logaddexp.reduce(e, 1, keepdims=True); LL[k] = lp(X, p, off)[np.arange(n), y]; e = np.empty((n, A))
            for z in range(10): a = fold == z; e[a] = lp(X[a], C.logit(X[~a], off[~a], y[~a])[0], off[a])
            hit = e[np.arange(n), y]; rk = (e > hit[:, None]).sum(1); CV[k] = np.stack([hit, rk == 0, rk < 3], 1); r[k] = dict(w=dict(zip(cols, p.round(4).tolist())))
            if cols:
                F_, o_ = C.gpu(X, off); Q = np.array([C.logit(F_, o_, y, np.bincount(g.integers(m, size=m), minlength=m)[f].astype(float), p)[0][:len(cols)] for _ in range(B)]); r[k]['ci'] = {a: np.quantile(Q[:, j], [.025, .975]).round(4).tolist() for j, a in enumerate(cols)}
        M = np.random.default_rng(1).multinomial(m, np.ones(m) / m, 2000); N = M @ np.bincount(f, minlength=m); ci = lambda v: [round(float(v.mean()), 4), *np.quantile(M @ np.bincount(f, v, m) / N, [.025, .975]).round(4).tolist()]
        for k in SETS: r[k]['gain'] = ci(LL[k] - LL['none']); r[k]['cv'] = dict(gain=ci(CV[k][:, 0] - CV['none'][:, 0]), top1=ci(CV[k][:, 1]), top3=ci(CV[k][:, 2]))
        r['none']['cv'] = dict(top1=ci(CV['none'][:, 1]), top3=ci(CV['none'][:, 2])); r['diff'] = {f'{a}-{b}': dict(gain=ci(LL[a] - LL[b]), cv=ci(CV[a][:, 0] - CV[b][:, 0]), top1=ci(CV[a][:, 1] - CV[b][:, 1])) for a, b in (('whole', 'past'), ('whole_r', 'past'), ('fill', 'past'), ('after', 'past'), ('past+after', 'past'), ('past+after', 'after'), ('whole', 'past+after'), ('fill', 'whole'), ('whole_r', 'whole'), ('whole', 'after'), ('fill', 'after'))}; out[nm] = r; print(nm, json.dumps(r), flush=True)
    f = os.path.join(dir_, 'infill.json'); out = json.load(open(f)) | out if only and os.path.exists(f) else out; json.dump(out, open(f, 'w'), indent=1)
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    if c == 'train': train(a[0], int(a[1]), int(a[2]) if len(a) > 2 else 6000)
    elif c == 'tables': tables(a[0], int(a[1]), a[2] if len(a) > 2 else W)
    elif c == 'fit': fit(a[0] if a else W, int(a[1]) if len(a) > 1 else 400, a[2].split(',') if len(a) > 2 else None)
