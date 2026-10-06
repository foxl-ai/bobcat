# sfh.py SAVE: evaluate step_facts_hold for the save's chapter steps
import pickle, sys
from pathlib import Path
import demos.pokemon.agent as AG
from demos.pokemon import ram
from demos.pokemon.emu import Emu
S = Path(sys.argv[1])
emu = Emu(Path('/opt/pokemon/game.gbc')); emu.load_file(S); emu.step(1)
a = AG.Agent(emu, None, 'x', None, walkthrough=Path('demos/pokemon/walkthrough.ko.txt').read_text())
a.memory = pickle.loads(S.with_suffix('.memory.pkl').read_bytes())
print('step', a.memory.step[:2], 'party', [m['species'] for m in ram.party(emu)])
ch = [l for l in a.guide_chapter().splitlines() if l.strip()]
for i, line in enumerate(ch):
    print(i, line[:30], a.step_facts_hold(line))
