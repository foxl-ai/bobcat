# chapters.py EVERY FPS PART...: YouTube chapters for video_tui's video of a chained run
import json, re, sys
from pathlib import Path
O = Path('/opt/pokemon/out'); every, fps = int(sys.argv[1]), int(sys.argv[2]); parts = sys.argv[3:]
cuts = []
for nxt in parts[1:]:
    cuts.append(int(re.search(r'frame (\d+)', (O / nxt / 'CONTINUES.txt').read_text()).group(1)))
cuts.append(1 << 60)
frames, start = [], 0
for p, c in zip(parts, cuts):
    part = sorted(int(f.stem) for f in (O / p / 'frames').glob('*.png') if start < int(f.stem) <= c)
    frames += part; start = frames[-1] if frames else start
sel = frames[::every]
def vt(frame):
    import bisect
    i = bisect.bisect_left(sel, frame)
    s = int(i / fps)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if len(sel) / fps >= 3600 else f"{s // 60}:{s % 60:02d}"
events = [(0, 'New game')]
b0 = 0; hof = []; snorlax = None; places = {'석영고원 사천왕의 방': 'The Elite Four', '석영고원 챔피언의 방': 'Lance, the Champion', '쾌속선 1층': 'The ship to Kanto',
                  '은빛 산 동굴 3': 'Red', '방울탑 옥상': 'Ho-Oh'}
seen = set()
for p, c in zip(parts, cuts):
    for line in open(O / p / 'decisions.jsonl'):
        r = json.loads(line); f = r.get('frames') or 0
        if f > c: break
        fa = r.get('facts') or {}
        b = fa.get('badges') or 0
        if b > b0:
            events.append((f, f'Badge {b}')); b0 = b
        pl = fa.get('place')
        if pl in places and places[pl] not in seen and b0 >= 8:
            seen.add(places[pl]); events.append((f, places[pl]))
        if any('전당등록 데이터를 쓰고' in x for x in (r.get('pages') or [])):
            hof.append(f)
        if snorlax is None and '포켓기어' in str(r.get('chosen') or '') and '라디오' in str(r.get('chosen') or ''):
            snorlax = f
if hof:  # the Champion beaten: the first Hall of Fame, and the last before the guide let the game go on
    events += [(hof[0], 'Champion beaten, the Hall of Fame'), (hof[-1] + 1, f'Hall of Fame no. {len(hof)}, then on to Kanto')]
if snorlax:
    events.append((snorlax, 'The radio wakes Snorlax'))
events.sort()
for f, name in events:
    print(vt(f), name)
