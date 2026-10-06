# itemcheck.py: for each guide step, the ROM item names it contains (what step_facts_hold will require)
import re
from pathlib import Path
from demos.pokemon import agent as AG
from demos.pokemon.emu import Emu
emu = Emu(Path('/opt/pokemon/game.gbc'))
a = AG.Agent(emu, None, 'x', None, walkthrough=Path('demos/pokemon/walkthrough.ko.txt').read_text())
names = a.item_names()
for ch, text in AG.walkthrough_sections(Path('demos/pokemon/walkthrough.ko.txt').read_text()).items():
    for line in [x for x in text.splitlines() if x.strip()]:
        hits = [n for n in names if len(n) >= 3 and n in line and not n.startswith('비전머신') and not n.endswith('볼')]
        if hits:
            print(ch, line[:14], hits)
