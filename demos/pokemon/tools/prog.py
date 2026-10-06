# prog.py GLOB: per run, badges, guide step, place, decisions, decisions since the step changed, minutes since
import glob, json, sys, time, os
for d in sorted(glob.glob('/opt/pokemon/out/' + sys.argv[1])):
    p = d + '/decisions.jsonl'
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    asked = [r for r in rows if r.get('kind') != 'journey']
    if not asked:
        continue
    last = asked[-1]
    f = last.get('facts') or {}
    step = tuple((f.get('step') or [0, 0])[:2])
    since = next((i for i in range(len(asked) - 1, -1, -1) if tuple(((asked[i].get('facts') or {}).get('step') or [0, 0])[:2]) != step), -1)
    t_since = (last['t'] - asked[since + 1]['t']) / 60 if since + 1 < len(asked) else 0
    stopped = ' STOPPED' if os.path.exists(d + '/STOPPED.txt') or os.path.exists(d + '/STUCK.txt') else ''
    ex = open(d + '/run.log').read().count('EXIT') if os.path.exists(d + '/run.log') else 0
    print(f"{d.split('/')[-1]:18} b={f.get('badges')} step={step[0]}.{step[1]} {str(f.get('place'))[:12]:12} d={len(asked)} same_step={len(asked) - since - 1} ({t_since:.0f} min){stopped}{' EXIT' if ex else ''} age={(time.time() - last['t']) / 60:.0f}m")
