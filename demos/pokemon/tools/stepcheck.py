# stepcheck.py: what each guide step's fact check will require (a dry reading of step_facts_hold)
import re
from pathlib import Path
from demos.pokemon import agent as AG
from demos.pokemon.emu import Emu
from demos.pokemon.maps import landmark_names
rom = '/opt/pokemon/game.gbc'
emu = Emu(Path(rom))
a = AG.Agent(emu, None, 'x', None, walkthrough=Path('demos/pokemon/walkthrough.ko.txt').read_text())
names = a.item_names()
marks = landmark_names(rom)[1:]
for ch, text in AG.walkthrough_sections(Path('demos/pokemon/walkthrough.ko.txt').read_text()).items():
    for line in [x for x in text.splitlines() if x.strip()]:
        req = []
        if "체육관 관장" in line:
            req.append('BADGE')
        for s in line.split('. '):
            req += ['WIN:' + n for n in re.findall(r"([가-힣]{2,4})[을를] 이긴다", s)]
        req += ['ALL:' + n for n in re.findall(r"([가-힣]{2,5})[을를] 모두 이긴다", line)]
        if "전당에 등록" in line: req.append('HOF')
        if "회복한다" in line: req.append('HEAL')
        for s in line.split('. '):
            req += ['CATCH:' + n for n in re.findall(r"야생 ([가-힣]+)[을를] [^.]*잡는다", s)]
        req += ['TALKED:' + w for w in re.findall(r"([가-힣]{2,4})(?:\([^)]*\))?(?:[을를] 찾아 |에게 )말을 걸고, 도와", line)]
        req += ['HM:' + h for h in re.findall(r"비전머신\d\d", line)]
        req += [f'FLAG:{f}' for words, f in AG.STEP_FLAGS if all(w in line for w in words)]
        req += ['CARD:' + n for n in ("라디오카드", "확장 카드") if n in line]
        if any(w in line for w in ("간다", "닿는다", "도착한다")):
            places = sorted((line.rfind(n), n) for n in marks if len(n) > 2 and n in line)
            if places: req.append('VISIT:' + places[-1][1])
        print(ch, line[:10], ' '.join(req))
