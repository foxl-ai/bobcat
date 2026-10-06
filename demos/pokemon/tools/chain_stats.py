# chain_stats.py OUT_JSON PART...: counts of a run continued from saves (parts in order, each cut where the next picked up)
import json, re, collections
from pathlib import Path
O = Path('/opt/pokemon/out')
import sys
parts = sys.argv[2:]
cuts = []
for nxt in parts[1:]:
    m = re.search(r'frame (\d+)', (O / nxt / 'CONTINUES.txt').read_text()); cuts.append(int(m.group(1)))
cuts.append(1 << 60)
rows = []
for p, c in zip(parts, cuts):
    for line in open(O / p / 'decisions.jsonl'):
        r = json.loads(line)
        if (r.get('frames') or 0) <= c:
            r['_part'] = p; rows.append(r)
asked = [r for r in rows if r.get('kind') != 'journey']
print('rows', len(rows), 'asked', len(asked), 'journey', len(rows) - len(asked))
print('by kind', collections.Counter(r.get('kind') for r in asked).most_common(14))
pages = [p for r in rows for p in (r.get('pages') or [])]
print('blackouts', sum('눈앞이 깜깜' in p for p in pages), 'caught', [p for p in pages if '잡았다' in p][:12])
wins = [p for p in pages if '승부에서 이겼다' in p]
print('trainer wins', len(wins), 'leaders', [p.split(' 와(과)')[0] for p in wins if any(t in p for t in ('체육관 관장', '사천왕', '챔피언', '레드'))][:40])
steps = [r for r in asked if r.get('kind') == 'step']
print('step questions', len(steps), 'done', sum(1 for r in steps if '끝' in str(r.get('chosen'))))
print('decided', collections.Counter(r.get('decided') for r in asked if r.get('kind') == 'overworld').most_common(8))
lead = [r for r in asked if r.get('kind') == 'lead']
print('lead questions', len(lead), collections.Counter(str(r.get('chosen'))[:16] for r in lead).most_common(5))
b0 = None; tl = []
for r in asked:
    b = (r.get('facts') or {}).get('badges')
    if b and (b0 is None or b > b0):
        tl.append((b, round((r.get('frames') or 0) / 59.7275 / 3600, 2), r['_part'][:6])); b0 = b
print('badge game-hours', tl)
print('final frames', rows[-1].get('frames'), 'game hours', round(rows[-1].get('frames') / 59.7275 / 3600, 1))

hof = [r for r in rows if any('전당등록 데이터를 쓰고' in p for p in (r.get('pages') or []))]  # one row per entry
first_hof = next((k for k, r in enumerate(asked, 1) if r is (hof[0] if hof else None)), None)
leaders = [p.split(' 와(과)')[0] for p in wins if any(t in p for t in ('체육관 관장', '챔피언', '레드'))]
out = {"blackouts": sum('눈앞이 깜깜' in p for p in pages), "trainerWins": len(wins),
       "red": any('레드 와(과)의 승부에서 이겼다' in p for p in pages),
       "hoOh": any(r.get('kind') == 'catch' and r.get('foe') == '칠색조' for r in asked),
       "eliteFourWins": sum('사천왕' in p for p in wins), "champion": sum('챔피언' in p for p in wins),
       "catches": [p.split('! ')[-1].replace('를(을) 잡았다', '') for p in pages if p.startswith('신난다!')],
       "leadQuestions": len(lead), "stepQuestions": len(steps), "journeyExits": len(rows) - len(asked),
       "badgeGameHours": [{"badges": b, "gameHours": h} for b, h, _ in tl],
       "gameHours": round(rows[-1].get('frames') / 59.7275 / 3600, 1), "parts": len(parts),
       # the Champion beaten: every Hall of Fame entry (the guide's Elite Four step held c561 there until
       # ca0f03b stopped asking for the Full Restore it said to use), and the first one
       "hallOfFameEntries": len(hof), "firstHallOfFameDecision": first_hof,
       "firstHallOfFameGameHours": round(hof[0]['frames'] / 59.7275 / 3600, 1) if hof else None}
json.dump(out, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print(out)
