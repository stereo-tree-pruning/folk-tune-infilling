"""Check of the stored tables of infill.py on the processor in double precision: for some tunes of a fold every substitution is scored over the whole reversed tune, one note at a time.   usage: test_infill.py [FOLD] [TUNES] [fp32]   (fp32: against the tables of check_prec.py)
Also checks that p(note | notes after) does not depend on the notes before, and that the gap-filling network does not see the hidden note."""
import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, pickle, numpy as np, torch; torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
import infill as I; from model import Net; A, T = I.A, I.T; fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0; N = int(sys.argv[2]) if len(sys.argv) > 2 else 12; W = I.W
def net(k): m = Net(A, (8, 5, 4, 7), T=T, d=192, L=4, h=6, p=.15) if k == 'r' else I.Fill(); m.load_state_dict(torch.load(os.path.join(W, f'net_{fold}{k}.pt'), weights_only=True, map_location='cpu')); return m.double().eval()
R, M = net('r'), net('m'); O = pickle.load(open(os.path.join(W, 'chg.pkl'), 'rb')); Q = os.path.join(W, sys.argv[3]) if len(sys.argv) > 3 else W; S = {k: pickle.load(open(os.path.join(Q, f'inf{k}_{fold}.pkl'), 'rb')) for k in 'rm'}; g = np.random.default_rng(0); ids = g.permutation(sorted(S['r']))[:N]; e = dict(after=0., whole=0., fill=0.); far = 0.; seen = 0.; pos = 0
soft = lambda v: v - np.logaddexp.reduce(v)
with torch.no_grad():
    for i in ids:
        o = O[i]; x = np.asarray(o['x']); c = torch.tensor(np.asarray(o['c'], np.int64)); cr = c.flip(0)[None]; n = len(x)
        for a, t in enumerate(o['t'][:3]):
            pos += 1; tot = np.empty(A)
            for y in range(A):
                z = x.copy(); z[t] = y; r = torch.tensor(z[::-1].copy(), dtype=torch.long)[None]; l = R(r, cr)[0].double(); tot[y] = l[torch.arange(n), r[0]].sum()
                if y == 0: base = l[n - 1 - t].numpy()
            e['after'] = max(e['after'], np.abs(np.exp(soft(base)) - np.exp(S['r'][i][a, 0])).max()); e['whole'] = max(e['whole'], np.abs(np.exp(soft(tot)) - np.exp(S['r'][i][a, 1])).max())
            z = x.copy(); z[:t] = g.integers(A, size=t); far = max(far, np.abs(R(torch.tensor(z[::-1].copy(), dtype=torch.long)[None], cr)[0, n - 1 - t].double().numpy() - base).max())
            z = x.copy(); z[t] = A; f = M(torch.tensor(z, dtype=torch.long)[None], c[None])[0, t].double().numpy(); e['fill'] = max(e['fill'], np.abs(np.exp(soft(f)) - np.exp(soft(S['m'][i][a, 0].astype(float)))).max())
print(f'fold {fold}: {len(ids)} tunes, {pos} positions; largest difference of a probability:', {k: float(f'{v:.2g}') for k, v in e.items()}, '; effect of the notes before on p(note | notes after):', float(f'{far:.2g}'))
