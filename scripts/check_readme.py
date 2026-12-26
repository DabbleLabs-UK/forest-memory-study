"""check_readme.py [RESULTS]: every memory/time cell of the article's results table against a results file
(default: results/large.txt, whose engine names simple12 and tl2 mean plain and tl2cgen)."""
import os, re, sys, statistics as st, collections, math
top = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
results = sys.argv[1] if len(sys.argv) > 1 else os.path.join(top, 'results', 'large.txt')
R = collections.defaultdict(list)
for l in open(results):
    m = re.match(r'(\S+)\s+(\S+)\s+rss\s+([\d.]+) MB.*exact (\w+) batch ([\d.]+)s', l)
    assert m and m[4] == 'True', l
    R[m[1], {'simple12': 'plain', 'tl2': 'tl2cgen'}.get(m[2], m[2])].append((float(m[3]), float(m[5])))
rows = ['h7_synth_clf_rf', 'h8_synth_reg_rf', 'h2_power_rf', 'h7_synth_clf_et', 'h8_synth_reg_et', 'h2_power_et']
eng = ['sklearn', 'treelite', 'tl2cgen', 'lean', 'plain', 'compact']
table = [l for l in open(os.path.join(top, 'README.md'), encoding='utf-8') if re.match(r'\| (synthetic|household)[^|]*(RF|ET) \| [\d.]+M \|', l)]
assert len(table) == 6
memory, speed, absent = 0, 0, 0
for m, line in zip(rows, table):
    cells = [c.strip() for c in line.split('|')[3:-1]]
    for e, c in zip(eng, cells):
        if (m, e) not in R:
            if c != '-':
                absent += 1
                print('not in results:', m, e, c)
            continue
        mem, t = (st.mean(x) for x in zip(*R[m, e]))
        a, b = (v.replace(',', '') for v in c.split('/'))
        if abs(float(a) - mem) > max(1.0, 0.02 * mem):
            memory += 1
            print('MEMORY differs', m, e, c, 'results %.1f MB' % mem)
        if abs(float(b) - t) > 0.51 * 10 ** -len(b.strip().split('.')[1]):
            speed += 1
M = lambda m, e: st.mean(x[0] for x in R[m, e]); T = lambda m, e: st.mean(x[1] for x in R[m, e])
span = lambda v: '%.2f to %.2f' % (min(v), max(v))
print('memory cells off by more than 2%:', memory, '| times that do not round to the article\'s:', speed, '| absent:', absent)
print('treelite/plain memory', span([M(m, 'treelite') / M(m, 'plain') for m in rows]))
print('sklearn/plain batch  ', span([T(m, 'sklearn') / T(m, 'plain') for m in rows]))
print('plain/compact memory ', span([M(m, 'plain') / M(m, 'compact') for m in rows]))
print('compact/plain batch  ', span([T(m, 'compact') / T(m, 'plain') for m in rows]))
print('plain MB', span([M(m, 'plain') for m in rows]), '| sklearn+treelite MB', span([M(m, e) for m in rows for e in ('sklearn', 'treelite')]))
