"""batch_numbers.py [--host=LEDGER] [--recorded=DIR:PREFIX:COMMIT --shown=RUN] DIR OUT BATCH... : the frozen batches' numbers for the post, from each run's own
evidence. DIR holds, per run, RUN.json (timeline.py) and RUN.run.log; a BATCH is LABEL:PREFIX:COMMIT
(e.g. A:fy:13803fe), its games every PREFIXnn-COMMIT in DIR. Per game: whether it reached sixteen badges
(run.log's "badges 16 at decision N"), its badge timeline (decisions and game hours), and for a game that
did not, where it stopped: badges, the guide's step, the decisions made on that step, the place. Nothing is
typed by hand: a stop's cause is named in the post from these facts."""
import json, re, sys
from pathlib import Path

args = sys.argv[1:]
HOST, RECORDED, SHOWN = None, None, None
while args and args[0].startswith('--'):
    flag, value = args.pop(0).split('=', 1)
    if flag == '--host':  # the host's record (pokemon_host.py's state file)
        HOST = value
    elif flag == '--recorded':  # DIR:PREFIX:COMMIT, the recorded games (timeline.py and chain_stats.py output in DIR)
        RECORDED = value
    elif flag == '--shown':  # the recorded game the videos are of
        SHOWN = value
D, OUT, specs = Path(args[0]), Path(args[1]), args[2:]
batches = []
for spec in specs:
    label, prefix, commit = spec.split(':')
    games = []
    for f in sorted(D.glob(f'{prefix}[0-9][0-9]-{commit}.json')):
        run = f.stem
        t = json.loads(f.read_text())
        log = (D / f'{run}.run.log').read_text(errors='replace')
        m = re.search(r'badges 16 at decision (\d+)', log)
        timeline = [x for x in t['timeline'] if x['badges'] <= 15]
        if m:  # the stop on the badge: its decision, at the last row's game time (a few seconds short)
            timeline.append({"badges": 16, "decision": int(m.group(1)), "gameHours": t['lastGameHours']})
        el = re.findall(r'^\[ *([0-9.]+)s\]', log, flags=re.M)
        tok = re.findall(r'tokens=(\d+)', log)
        g = {"game": int(run[len(prefix):len(prefix) + 2]), "run": run, "reached16": bool(m),
             "wallHours": round(float(el[-1]) / 3600, 2) if el else None, "inputTokens": int(tok[-1]) if tok else None,
             "badges": timeline[-1]['badges'] if timeline else 0, "decisions": t['decisions'],
             "gameHours": t['lastGameHours'], "timeline": timeline}
        if not m:
            g["stopped"] = {"step": t['lastStep'], "decisionsOnStep": t['decisionsOnLastStep'], "place": t['lastPlace']}
        games.append(g)
    won = sorted(g['gameHours'] for g in games if g['reached16'])
    batches.append({"label": label, "commit": commit, "games": len(games), "reached16": len(won),
                    "gameHoursAt16": {"min": won[0], "median": won[len(won) // 2], "max": won[-1]} if won else None,
                    "runs": games})
host = None
if HOST:  # the GPU host the batches (and the work before them) ran on, from its own ledger
    h = json.loads(Path(HOST).read_text())
    h = h if h.get("terminated") and h.get("instance_hours") else h.get("previous", {})
    host = {"gpu": "RTX PRO 6000", "hours": h.get("instance_hours"), "usd": h.get("cost_usd_estimate"),
            "usdPerHour": h.get("usd_per_hour")}
recorded = None
if RECORDED:  # games played after the batches at one of their commits, recorded frame by frame
    rdir, rprefix, rcommit = RECORDED.split(':')
    rgames = []
    for f in sorted(Path(rdir).glob(f'{rprefix}[0-9][0-9]-{rcommit}.json')):
        t = json.loads(f.read_text())
        x = json.loads((Path(rdir) / f'{f.stem}.extras.json').read_text())
        at16 = next((s for s in t['timeline'] if s['badges'] == 16), None)
        rgames.append({"run": f.stem, "decisions": t['decisions'], "gameHours": t['lastGameHours'],
                       "reached16": at16 is not None, "at16": at16, "red": x.get('red', False), "hoOh": x.get('hoOh', False),
                       "timeline": t['timeline']})
    recorded = {"commit": rcommit, "games": rgames, "shown": SHOWN}
OUT.write_text(json.dumps({"batches": batches, "recorded": recorded, "host": host}, ensure_ascii=False, indent=1) + "\n")
for b in batches:
    print(b['label'], b['commit'], f"{b['reached16']}/{b['games']}", b['gameHoursAt16'])
    for g in b['runs']:
        if not g['reached16']:
            print('   ', g['run'], g['badges'], g['stopped'])
