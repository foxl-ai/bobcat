# research.py: what the winning game's decision log says about Bobcat's choices
import json, re, statistics, collections
from pathlib import Path
O = Path('/opt/pokemon/out')
parts = ['final561-fc160c5', 'c561a-4dd5e6c', 'c561b-ca0f03b', 'c561c-8aa8925', 'c561d-f9af8df', 'c561e-22a9ab3']
cuts = [int(re.search(r'frame (\d+)', (O / n / 'CONTINUES.txt').read_text()).group(1)) for n in parts[1:]] + [1 << 60]
rows = []
for p, c in zip(parts, cuts):
    for line in open(O / p / 'decisions.jsonl'):
        r = json.loads(line)
        if (r.get('frames') or 0) <= c and r.get('kind') != 'journey':
            rows.append(r)
ov = [r for r in rows if r.get('kind') == 'overworld']
def top(r):
    a = (r.get('probs') or {}).get('action') or {}
    return max(a.values()) if a else None
fol = [top(r) for r in ov if str(r.get('decided', '')).startswith('bobcat') and top(r) is not None]
ovr = [top(r) for r in ov if str(r.get('decided', '')).startswith('rule') and top(r) is not None]
print('overworld top-p followed median %.2f (n=%d), set aside median %.2f (n=%d)' % (statistics.median(fol), len(fol), statistics.median(ovr), len(ovr)))
bt = [r for r in rows if r.get('kind') == 'battle']
ps = [r.get('p') for r in bt if isinstance(r.get('p'), (int, float))]
print('battle chosen-p median %.2f, share >= 0.8: %.0f%%' % (statistics.median(ps), 100 * sum(p >= 0.8 for p in ps) / len(ps)))
pages = collections.Counter()
for r in bt:
    for pg in r.get('pages') or []:
        if pg.startswith('효과는'):
            pages[pg] += 1
print('effect lines after battle turns', pages.most_common(4))
ms = collections.defaultdict(list)
for r in rows:
    if isinstance(r.get('ms'), (int, float)) and r['ms'] > 0:
        ms[r.get('kind')].append(r['ms'])
print('latency p50 ms', {k: round(statistics.median(v)) for k, v in ms.items() if len(v) > 20})
models = collections.Counter(r.get('model') for r in rows if r.get('model'))
print('models', models.most_common(4))
st = [r for r in rows if r.get('kind') == 'step']
print('step noul p: done', sum(1 for r in st if (r.get('p') or 0) >= 0.8), 'of', len(st), 'median p %.2f' % statistics.median([r.get('p') or 0 for r in st]))
yn = collections.Counter(r.get('chosen') for r in rows if r.get('kind') == 'yes_no')
print('yes/no', yn.most_common(3))
