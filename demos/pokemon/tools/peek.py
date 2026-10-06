# peek.py RUN [N] [FILTER]: the last N asked rows (kind, place, xy, step, chosen, top options)
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + '/decisions.jsonl')]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
flt = sys.argv[3] if len(sys.argv) > 3 else ''
rows = [r for r in rows if flt in json.dumps(r, ensure_ascii=False)] if flt else rows
for r in rows[-n:]:
    f = r.get('facts') or {}
    probs = r.get('probs') or {}
    top = ''
    if isinstance(probs, dict):
        for q, v in probs.items():
            if isinstance(v, dict) and v and all(isinstance(x, (int, float)) for x in v.values()):
                top += f" {q}:" + ",".join(f"{k[:18]}={p:.2f}" for k, p in sorted(v.items(), key=lambda kv: -kv[1])[:3])
    print(r.get('kind'), f.get('place'), f.get('xy'), (f.get('step') or [0, 0, ''])[1], '|', str(r.get('chosen'))[:50], '|', top[:230], '| pages:', ' / '.join(r.get('pages') or [])[:120])
