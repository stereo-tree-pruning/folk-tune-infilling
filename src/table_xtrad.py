"""results/x_*/choice*.json -> tables/xtrad.tex and xtrad_all.tex (more columns)"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); R = lambda s, ng=False: json.load(open(os.path.join(H, '..', 'results', 'x_' + s, 'choice_ng.json' if ng else 'choice.json'))); N = dict(nl='Dutch', en='English', jp='Japanese')
def f(x): s = f'{abs(x):.2f}'; s = s[1:] if s[0] == '0' else s; return ('$-$' if round(x, 2) < 0 else '') + s
ci = lambda v, c: f'{f(v)} [{f(c[0])}, {f(c[1])}]'
def cell(r, k='isolated'): r = r[k]; return f"{r['notes']:,}", str(r['fams']), ci(r['whole'], r['whole_ci']), ci(r['past'], r['past_ci'])
G3 = lambda t: '%s [%s, %s]' % tuple(('$-$' if x < 0 else '') + f'{abs(x):.3f}'.lstrip('0') for x in t)
A = []
for c, n in N.items():
    r = R(c); m = cell(r); A.append(f"{n} & {m[0]} & {m[2]} & {m[3]} & {f(R(c + '_past')['isolated']['whole'])} & {f(R(c + '_none')['isolated']['whole'])} & {f(R(c + '_whole')['isolated']['whole'])}" + r'\\')
open(os.path.join(H, '..', 'tables', 'xtrad.tex'), 'w').write('\\begin{tabular}{@{}lrllrrr@{}}\n\\toprule\n& & & & \\multicolumn{3}{c}{$w$ of simulated singers}\\\\\\cmidrule(l){5-7}\n& $n$ & $w$ & $b$ & past & none & whole\\\\\\midrule\n' + '\n'.join(A) + '\n\\bottomrule\n\\end{tabular}\n')
S = []
for c, n in N.items():
    p = json.load(open(os.path.join(H, '..', 'results', 'x_' + c, 'prep.json'))); S.append(r'\multicolumn{7}{@{}l}{\emph{' + f"{n}: {p['tunes']:,} tunes, {p['families']} families of at least 4" + (f", identity threshold {p['threshold']:.2f}" if c != 'nl' else '') + r'}}\\')
    for nm, s, ng, k in (('isolated', c, 0, 'isolated'), ('isolated, no insertion nearby', c, 0, 'isolated_tight'), ('all changes', c, 0, 'all'), ('isolated, Markov model', c, 1, 'isolated'), ('simulated: whole tune', c + '_whole', 0, 'isolated'), ('simulated: notes before', c + '_past', 0, 'isolated'), ('simulated: each half the time', c + '_half', 0, 'isolated'), ('simulated: neither', c + '_none', 0, 'isolated')):
        r = R(s, bool(ng)); m = cell(r, k); S.append(f"\\quad {nm} & {m[0]} & {m[1]} & {m[2]} & {m[3]} & {f(r[k]['freq'])} & {G3(r[k]['whole_minus_past'])}" + r'\\')
open(os.path.join(H, '..', 'tables', 'xtrad_all.tex'), 'w').write('\\begin{tabular}{@{}lrrllrl@{}}\n\\toprule\nsample & $n$ & fam. & $w$ & $b$ & $u$ & whole minus past\\\\\\midrule\n' + '\n'.join(S) + '\n\\bottomrule\n\\end{tabular}\n')
