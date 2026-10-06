# highlights.py OUT_JSON PART...: the moments of a chained run worth a clip, as game-frame ranges for
# video_tui --from-frame/--to-frame: each gym leader's battle that won the badge, the Elite Four and
# the Champion of the first Hall of Fame, Snorlax woken by the radio, Red, and Ho-Oh
import json, re, sys
from pathlib import Path
O = Path('/opt/pokemon/out'); out_path = Path(sys.argv[1]); parts = sys.argv[2:]
cuts = [int(re.search(r'frame (\d+)', (O / n / 'CONTINUES.txt').read_text()).group(1)) for n in parts[1:]] + [1 << 60]
rows = []
for p, c in zip(parts, cuts):
    for line in open(O / p / 'decisions.jsonl'):
        r = json.loads(line)
        if r.get('frames') is not None and r['frames'] <= c:
            rows.append(r)
F = lambda i: rows[max(0, min(i, len(rows) - 1))]['frames']
CH = re.compile(r'^(체육관 관장|사천왕|챔피언|포켓몬 트레이너) ?([가-힣]+)\(이\)가 승부를 걸어왔다')
challenges, badge_at, hof, snorlax, hooh = [], [], None, None, None
b0 = 0
for i, r in enumerate(rows):
    for page in r.get('pages') or []:
        m = CH.match(page)
        if m and (m.group(1) != '포켓몬 트레이너' or m.group(2) == '레드'):
            challenges.append((i, m.group(1), m.group(2)))
        if hof is None and '전당등록 데이터를 쓰고' in page:
            hof = i
        if hooh is None and '야생의 칠색조' in page:
            hooh = i
    b = (r.get('facts') or {}).get('badges') or 0
    if b > b0:
        badge_at.append((i, b)); b0 = b
    if snorlax is None and '라디오' in str(r.get('chosen') or '') and '포켓기어' in str(r.get('chosen') or ''):
        snorlax = i
def end_of(i, pad=600):
    """The battle's end: the first overworld answer after row i, and a little of what followed."""
    j = i + 1
    while j < len(rows) - 1 and rows[j].get('kind') not in ('overworld', 'journey'):
        j += 1
    return F(j) + pad
clips = []
for i, b in badge_at:
    leader = [c for c in challenges if c[0] <= i and c[1] == '체육관 관장']
    if leader:
        k, cls, who = leader[-1]
        clips.append({'key': f'badge{b}', 'who': f'{cls} {who}', 'badge': b, 'from_frame': F(k - 1), 'to_frame': F(i) + 300})
if hof is not None:
    e4 = [c for c in challenges if c[0] <= hof and c[1] in ('사천왕', '챔피언')]
    first = max(k for k, c in enumerate(e4) if c[2] == '일목')
    for k, cls, who in e4[first:]:  # (the Champion's battle runs into the Hall of Fame: no overworld between)
        clips.append({'key': f'e4-{who}', 'who': f'{cls} {who}', 'from_frame': F(k - 1),
                      'to_frame': F(hof - 1) + 600 if cls == '챔피언' else end_of(k)})
    clips.append({'key': 'hall-of-fame', 'who': '전당 등록', 'from_frame': F(hof - 1) + 600, 'to_frame': F(hof - 1) + 6000})
if snorlax is not None:
    clips.append({'key': 'snorlax', 'who': '잠만보를 깨운다', 'from_frame': F(snorlax - 1), 'to_frame': end_of(snorlax + 1, 300)})
red = [c for c in challenges if c[2] == '레드']
if red:
    k = red[-1][0]
    clips.append({'key': 'red', 'who': '포켓몬 트레이너 레드', 'from_frame': F(k - 1), 'to_frame': F(k) + 20000})
if hooh is not None:
    clips.append({'key': 'ho-oh', 'who': '칠색조', 'from_frame': F(hooh - 6), 'to_frame': F(len(rows) - 1) + 600})
clips.sort(key=lambda c: c['from_frame'])
for c in clips:  # one recorded frame a game second: at 30 a second, at most 15 s a clip; a short moment
    c['seconds'] = round((c['to_frame'] - c['from_frame']) / 59.7275)  # slower, to last 8 s (at 6 a second at least)
    c['every'] = max(1, -(-c['seconds'] // 450))
    c['fps'] = 30 if c['seconds'] >= 240 else max(6, round(c['seconds'] / 8))
    c['game_time'] = '%d:%02d' % divmod(int(c['from_frame'] / 59.7275 / 60), 60)
    print(c['key'], c['who'], c['from_frame'], c['to_frame'], c['seconds'], 's')
out_path.write_text(json.dumps(clips, ensure_ascii=False, indent=1))
