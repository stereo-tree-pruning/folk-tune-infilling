"""Rounding: the probabilities of the main analysis are computed with 16-bit arithmetic inside the networks. This script computes them again with 32 bits for the real families (all three kinds of networks) and fits the weights again.
usage: check_prec.py tables | then infill.py fit results/fp32 100 | check_prec.py compare      (results/fp32/, about ten minutes)"""
import sys, os, json, glob, shutil, pickle, contextlib, numpy as np; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(H, 'results'); P = os.path.join(R, 'fp32')
if sys.argv[1] == 'tables':
    import torch; torch.autocast = lambda *a, **k: contextlib.nullcontext()
    import choice as C, infill as I; os.makedirs(P, exist_ok=True); [shutil.copyfile(os.path.join(R, f), os.path.join(P, f)) for f in ('chg.pkl', 'chg_run.pkl')]; C.CP = os.path.join(R, 'chg.pkl'); C.TAG = '_fp32'
    for k in range(10):
        C.tables(k); os.replace(os.path.join(C.W, f'cht_fp32_{k}.pkl'), os.path.join(P, f'cht_{k}.pkl')); torch.cuda.empty_cache()
        for m in 'rm': I.tables(m, k, P); torch.cuda.empty_cache()
if sys.argv[1] == 'compare':
    import infill as I; a, b = I.load(R), I.load(P); N = np.arange(len(a['y'])); D = {c: np.abs(a['P'][N, j, a['y']] - b['P'][N, j, a['y']]) for j, c in enumerate(I.COL)}; print({c: dict(mean=round(float(v.mean()), 4), p95=round(float(np.quantile(v, .95)), 3), max=round(float(v.max()), 3)) for c, v in D.items()})
    x, y = (json.load(open(os.path.join(d, 'infill.json'))) for d in (R, P)); m = 0
    for s in y:
        for k in I.SETS:
            u, v = x[s][k], y[s][k]; d = max([abs(u['w'][c] - v['w'][c]) for c in u['w']]); m = max(m, d); print(s, k, u['w'], v['w'], 'gain', u['gain'][0], v['gain'][0], 'top1', u['cv']['top1'][0], v['cv']['top1'][0])
    print('largest difference of a weight', round(m, 4), 'of a gain', max(abs(x[s][k]['gain'][0] - y[s][k]['gain'][0]) for s in y for k in I.SETS))
