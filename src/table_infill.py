"""Tables of infill.py: weights with the right-to-left and the gap-filling networks (sides), prediction on held-out families (heldout). Writes tables_color/{sides,heldout}.tex and results/numbers_infill.json; prints the two criteria"""
import os, json
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(H, 'results'); OUT = os.path.join(H, 'tables_color'); J = lambda d='': json.load(open(os.path.join(R, d, 'infill.json')))
def zebra(rows, color=lambda r: None):
    out = []
    for z, r in enumerate(rows): c = color(r) or ('tabzebra' if z % 2 else None); out.append((r'\rowcolor{%s}' % c if c else '') + r + r'\\')
    return '\n'.join(out)
def put(name, tex): open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf8', newline='\n').write(tex); print(tex)
def n(v, d=2): s = f'{v:.{d}f}'; s = s.replace('0.', '.', 1) if abs(v) < 1 else s; return ('$-$' + s[1:]) if s.startswith('-') else s
real = J(); sim = {k: J('semi_' + k) for k in ('whole', 'half', 'past') if os.path.exists(os.path.join(R, 'semi_' + k, 'infill.json'))}
ci = lambda v, c: f'{n(v)} [{n(c[0])}, {n(c[1])}]'; P = [('whole|past', 'whole', 'left to right (main analysis)'), ('whole_r|past', 'whole_r', 'right to left'), ('fill|past', 'fill', 'gap filling'), ('past+after', 'after', 'right to left, notes after only')]
def row(k, a, nm):
    o = [nm]
    for s in ('isolated', 'all'): r = real[s][k]; w, b = r['w'][a], r['w']['past']; B = lambda x, t: r'\best{%s}%s' % (n(x), t[len(n(x)):]) ; tw, tb = ci(w, r['ci'][a]), ci(b, r['ci']['past']); o += [B(w, tw) if w > b else tw, B(b, tb) if b > w else tb]
    return ' & '.join(o + [ci(sim[z]['isolated'][k]['w'][a], sim[z]['isolated'][k]['ci'][a]) for z in ('past', 'whole')])
N = {s: real[s]['notes'] for s in ('isolated', 'all')}; c = lambda v: f'{v:,}'
put('sides', '{\\tabstyle\n\\begin{tabular}{@{}lllllll@{}}\n\\toprule\n\\rowcolor{tabhead}& \\multicolumn{2}{c}{isolated (%s)} & \\multicolumn{2}{c}{all (%s)} & \\multicolumn{2}{c@{}}{$w$, simulated singers}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n\\rowcolor{tabhead}network for the later notes & $w$ & $b$ & $w$ & $b$ & notes before & whole tune\\\\\n\\midrule\n' % tuple(map(c, N.values())) + zebra([row(*p) for p in P]) + '\n\\bottomrule\n\\end{tabular}}%\n')
Q = [('none', 'distance and pitch frequency only'), ('past', 'notes before'), ('after', 'notes after (right to left)'), ('past+after', 'notes before and notes after, two weights'), ('whole', 'whole tune, left to right'), ('whole_r', 'whole tune, right to left'), ('fill', 'whole tune, gap filling'), ('whole|past', 'whole tune, left to right, and notes before'), ('whole_r|past', 'whole tune, right to left, and notes before'), ('fill|past', 'whole tune, gap filling, and notes before')]
def held(k, nm, s):
    r = real[s]; o = [r'\quad ' + nm]; top = lambda m: max(r[q]['cv'][m][0] for q, _ in Q if m in r[q]['cv'])
    for m, u, d in (('gain', 1, 3), ('top1', 100, 1), ('top3', 100, 1)):
        if m not in r[k]['cv']: o.append('0'); continue
        v = r[k]['cv'][m]; t = [n(u * x, d) if u == 1 else f'{u * x:.{d}f}' for x in v]; o.append((r'\best{%s}' % t[0] if v[0] == top(m) else t[0]) + f' [{t[1]}, {t[2]}]')
    return ' & '.join(o)
block = lambda s, t: r'\rowcolor{tabref}\multicolumn{4}{@{}l}{\emph{%s}}\\' % t + '\n' + zebra([held(*q, s) for q in Q])
put('heldout', '{\\tabstyle\n\\begin{tabular}{@{}llll@{}}\n\\toprule\n\\rowcolor{tabhead}predictor of the new note & gain (nats) & first (\\%) & first three (\\%)\\\\\n\\midrule\n' + block('isolated', f"isolated changes ({c(N['isolated'])})") + '\n\\midrule\n' + block('all', f"all changes, one at a time ({c(N['all'])})") + '\n\\bottomrule\n\\end{tabular}}%\n')
C1 = {s: {k: real[s]['diff'][k]['gain'] for k in ('whole-past', 'whole_r-past', 'fill-past')} for s in ('isolated', 'all')}; C2 = {s: dict(real=[real[s]['past+after']['w']['after'], *real[s]['past+after']['ci']['after']], forward=[sim['past'][s]['past+after']['w']['after'], *sim['past'][s]['past+after']['ci']['after']]) for s in ('isolated',)}
D = {s: real[s]['diff'] for s in ('isolated', 'iso_whole', 'all')}; out = dict(criterion1=C1, criterion2=C2, criterion1_met=all(C1['isolated'][k][1] > 0 for k in ('whole_r-past', 'fill-past')), criterion2_met=C2['isolated']['real'][1] > 0 and C2['isolated']['real'][0] > C2['isolated']['forward'][2], diff=D, sim={k: {s: {m: v[s][m] for m in ('whole|past', 'whole_r|past', 'fill|past', 'past+after')} | dict(diff=v[s]['diff']) for s in ('isolated',)} for k, v in sim.items()}); json.dump(out, open(os.path.join(R, 'numbers_infill.json'), 'w'), indent=1); print(json.dumps({k: out[k] for k in ('criterion1', 'criterion2', 'criterion1_met', 'criterion2_met')}))
