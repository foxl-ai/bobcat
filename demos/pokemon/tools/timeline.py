"""timeline.py RUN < decisions.jsonl > RUN.json: one run's badge timeline from its decision rows: for each
badge count, the decision number and the game hours (frames) of the first row that shows it; and where
the run was at its last row (the guide's step, the decisions made on that step, the place). A run that
stopped on its sixteenth badge has no row with it: run.log says "badges 16 at decision N" (batch_numbers.py
adds it). Streamed, so a 50 MB log needs no disk:

    gzip -dc results/runs/RUN/decisions.jsonl.gz | python3 tools/timeline.py RUN > RUN.json
"""
import json, sys
FPS = 59.7275
run = sys.argv[1]
have, n, frames, out = 0, 0, 0, []
step, on_step, place = None, 0, None
for line in sys.stdin:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get('kind') == 'journey':
        continue
    n += 1
    frames = r.get('frames') or frames
    f = r.get('facts') or {}
    b = f.get('badges') or 0
    st = tuple((f.get('step') or [None, None])[:2])
    if st[0] is not None:
        on_step = on_step + 1 if st == step else 1
        step = st
    place = f.get('place') or place
    if b > have and b <= 16:
        for k in range(have + 1, b + 1):
            out.append({"badges": k, "decision": n, "gameHours": round(frames / FPS / 3600, 2)})
        have = b
print(json.dumps({"run": run, "decisions": n, "lastGameHours": round(frames / FPS / 3600, 2), "timeline": out, "lastStep": list(step) if step else None, "decisionsOnLastStep": on_step, "lastPlace": place}))
