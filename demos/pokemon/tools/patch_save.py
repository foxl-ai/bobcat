# patch_save.py SAVE OUT CHAPTER STEP [CARD_BITS]: a saved game with the guide's step set to CHAPTER's
# STEP (1-based) and, for a shadow test only, Pokégear card bits set (2: the radio card, which the
# Johto chapter gives in a run from a new game); the guide is the source tree's at the cwd
import pickle, sys
from pathlib import Path
from demos.pokemon import ram
from demos.pokemon.agent import walkthrough_sections
from demos.pokemon.emu import Emu
save, out, ch, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
bits = int(sys.argv[5]) if len(sys.argv) > 5 else 0
m = pickle.loads(save.with_suffix('.memory.pkl').read_bytes())
lines = [x for x in walkthrough_sections(Path('demos/pokemon/walkthrough.ko.txt').read_text())[ch].splitlines() if x.strip()]
m.step = (ch, n - 1, lines[n - 1])
emu = Emu(Path('/opt/pokemon/game.gbc')); emu.load_file(save); emu.step(1)
if bits:
    emu.pb.memory[ram.POKEGEAR_FLAGS] = ram.read(emu, ram.POKEGEAR_FLAGS) | bits
print('cards', ram.pokegear_cards(emu), 'badges', ram.badges(emu), 'pos', ram.position(emu))
out.parent.mkdir(parents=True, exist_ok=True)
emu.save_file(out.with_suffix('.state'))
out.with_suffix('.memory.pkl').write_bytes(pickle.dumps(m))
print('step', m.step[:2], m.step[2][:50])
