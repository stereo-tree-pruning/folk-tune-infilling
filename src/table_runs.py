"""results/runs_run.json and results/runs_{whole,past,freq}/runs.json -> tables/runs.tex"""
import json, os; H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); J = lambda p: json.load(open(os.path.join(R, p)))
def f(x): s = f'{abs(x):.2f}'.lstrip('0'); return ('$-$' if round(x, 2) < 0 else '') + s
ci = lambda v, c: f'{f(v)} [{f(c[0])}, {f(c[1])}]'; L = []
A = [('tune families', J('runs_run.json'), ''), ('\\quad no inserted note nearby', J('runs_run.json'), '_whole'), ('\\midrule simulated: whole tune', J('runs_whole/runs.json'), ''), ('simulated: notes before', J('runs_past/runs.json'), ''), ('simulated: neither', J('runs_freq/runs.json'), '')]
for nm, d, s in A: L.append(nm + ''.join(f" & {d[n + s]['runs']:,} & {ci(d[n + s]['w'], d[n + s]['w_ci'])} & {ci(d[n + s]['b'], d[n + s]['b_ci'])}" for n in '123') + r'\\')
open(os.path.join(H, '..', 'tables', 'runs.tex'), 'w', newline='\n').write('\\begin{tabular}{@{}lrllrllrll@{}}\n\\toprule\n& \\multicolumn{3}{c}{one note} & \\multicolumn{3}{c}{two neighbouring notes} & \\multicolumn{3}{c}{three neighbouring notes}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n& $n$ & $w$ & $b$ & $n$ & $w$ & $b$ & $n$ & $w$ & $b$\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n'); print('\n'.join(L))
