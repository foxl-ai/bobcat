# Bobcat plays Pokémon Gold (Korean)

Bobcat never generates text. It answers typed questions about a state: a Choice among the
options in the request, a Noul (a probability that a statement is true), or a Score. This
directory turns the Korean edition of Pokémon Gold into such questions and plays the game
with the answers.

The harness is a status checker. It reads the game (the screen's text and the RAM), states
the facts, and lists the actions the game allows at that moment. Bobcat picks. The harness
then carries out the picked action: it walks the path to the chosen door, presses the
buttons of the chosen menu item, and so on. It does not choose.

You need your own dump of the cartridge. No ROM, save state or game asset is in this
repository.

The write-up is [Bobcat Plays Pokémon Gold](https://foxl.ai/blog/bobcat-plays-pokemon-gold).

**Which code this is.** The post measures two batches of twenty new games each, every game
played from the same new game to its sixteenth badge with nothing changed while they ran:
batch A at commit `13803fe` and batch B at commit `6c233f1`. The three recorded games (the
video is the first to finish) and the random control were played afterwards at `6c233f1`, from
the same new game. The harness files here are the tree of `6c233f1`;
`results/patches/batchA-13803fe-to-batchB-6c233f1.diff` is the change from batch A's code to it,
so batch A's code can be rebuilt from this tree. Commit IDs refer to the development
repository, which is not public.

`post_numbers.py` and `tools/` (`batch_numbers.py`, `timeline.py`, `media_run.sh` and the rest)
are later versions where they differ: they only read logs, and they wrote the post's numbers,
figures and videos from the logs in `results/`. `demos/bobcat_client.py` names `bobcat-1.1` as
its default model; the harness always passes the model it asks.

## Files

| File | What it does |
|---|---|
| `emu.py` | PyBoy, headless; frame recording for the video |
| `intro.py` | the fixed intro script: boot, the preset name 골드 |
| `ram.py` | RAM offsets: position, party, bag, badges (pret's `pokegold` map, shifted for the Korean build) |
| `text.py`, `screen.py` | the Korean character set, read from the ROM font; dialog boxes and menus read from pixels |
| `world.py`, `maps.py`, `nav.py` | collision from the ROM, the areas of each map, one-way ledges, surfing, shortest paths |
| `battle.py` | the battle struct: both Pokémon, moves, PP, the fight menu |
| `labels.py` | Korean names for places, people and objects; map constants from pret |
| `agent.py` | the questions: where to go, what to do, battle, menus, the walkthrough step, whether to catch |
| `policy.py` | Bobcat over HTTP (`gpu-split`: Bobcat for the overworld, walkthrough and prompts, Bobcat Flash for battles), a random-answer control, a stub for tests |
| `guide.ko.txt` | the fixed guide in every overworld state: the goal and a few lines of advice |
| `walkthrough.ko.txt` | the strategy guide: one chapter per badge count, written for this demo and published as it was used |
| `run.py` | one run: `--start` a state, `--walkthrough`, `--record` frames, `--resume` a saved game |
| `tui.py` | the state Bobcat is sent, laid out as terminal panels (the same text is the request) |
| `ledger.py` | a run's numbers from its own log: decisions by kind, the rule tally, tokens, badge times |
| `video.py` | the recorded frames next to the decision that was being carried out |
| `video_tui.py` | the video in the post: the game beside the panels Bobcat was sent, its top options with buttons and probabilities, and the log; `--run` once per part |
| `post_numbers.py` | the post's numbers and figure data from the ledgers |
| `tools/` | a batch's numbers from its runs (`timeline.py`: one run's badge timeline from its log; `batch_numbers.py`: the batches' table, the stalled games and the cost), a run's counts from the game's own words (`chain_stats.py`, `chainledger.sh`, `research.py`), the video's chapters, highlight clips and reel (`chapters.py`, `highlights.py`, `reel.py`, `media_run.sh`), dry readings of the guide's fact checks (`stepcheck.py`, `itemcheck.py`, `sfh.py`), a save's guide step rewritten (`patch_save.py`), and progress views (`prog.py`, `peek.py`) |
| `results/` | the two batches' run logs and table, the decision logs of the recorded games, the random control and the six games that stalled, the recorded game's ledgers, and the patch from batch A to batch B (below) |
| `buttons.py` | the button-level baseline (Bobcat presses buttons from a text grid) |

## What Bobcat is asked

- **Where to go and what to do**, one request with two Choices. The destinations are the
  places the current walkthrough step names, places heard in dialog (in the last 150 pages, and not
  only named by a later chapter of the guide),
  the towns on the Pokégear map (visited or not), the last special buildings, the nearest
  Pokémon Center,
  "level up here" and "look around". The actions are the exits the player can walk to, the
  people and objects in reach, signs, water and trees for field moves, grass, HM
  teaching, a hidden item the guide's step points at by its tile, walking to a tile the step names
  on this map (not again once stood on during the step), Fly to a town of this region
  visited before that the step or the last dialog names, the bag's medicine for a Pokémon under half
  its HP (a Revive for a fainted one; not where a Pokémon Center heals), and the Pokégear radio
  where a sleeping Snorlax blocks the road (tuning it to the Poké Flute, 20.0, is carried out
  from the RAM's knob). Each exit says where it leads and whether it leads towards each
  destination (the Pokégear map's geography, computed from the ROM's map links). Every request
  also says what did not work (a move with no effect, an exit that led nowhere, a battle lost,
  with the foe and the party's levels). Beside a gym leader, it says how many of the party
  have fainted or are under half their HP.
- **Battle**: every turn, among the moves with PP left, switching, healing items, balls and
  running. The opponent's types are not given; the game's own words after a move ("효과는
  굉장했다") are noted on that move against that kind of foe.
- **The walkthrough step** (a Noul): "have I finished this step?", only for a step whose end
  the game does not record (below), after each new story conversation. Steps only move
  forward, at 0.8.
- **Prompts and menus**: yes/no, shop lists (each good with how many the bag holds and whether
  the step names it), which move to forget, who to send out.
- **Catching** (a Noul) in a wild battle when the step says to catch something, and then
  which ball.
- **Who leads** (a Choice, "keep the order" among them), once a visit at a Pokémon Center
  with the party healed, when the one in front is 8 or more levels above another that can fight,
  or 16 or more below the strongest; the question says the game's rule that the one sent out
  first shares the experience.

## Fixed rules

These are not Bobcat's decisions. The overworld ones are logged in each decision row as
`decided: rule_*`; the others are written into the run's action history (saved with every
save) and counted by `ledger.py` as `overrides`. Thresholds are the code's (`agent.py`).

**Loop guards on the overworld action** (the action carried out is then Bobcat's most
probable remaining one that serves its destination):

- a person who gave the same reply from the same spot 3 times, or a sign read twice, is not
  offered (`rule_repeat_person_or_sign`); someone who moved since may be spoken to again, until
  they have said the same words 5 times wherever they stood; a person whose talk starts a battle
  is exempt until they say the same words twice without one, and a talk that starts a battle again
  is not a repeat; the gym leader on the leader's step is never set aside this way; boulders,
  breakable rocks, water, trees, whirlpools and waterfalls are not signs that repeat (a field move
  is used again on each visit); a key item gained or given clears these records;
- an action picked 4 times in the last 50 on a map is not offered (`rule_repeated_action`);
- a warp to another part of the same map is not marked as the way to a destination after 4
  uses in the last 50 actions there;
- an exit that failed twice is not offered (`rule_blocked_exit`); 5 walks to it cut short in a
  row count as one failure, but never a walk cut short by a script or words (a battle starting,
  a scene); failed ways are offered again after 300 decisions;
- a destination reached 5 times on one step is set aside until the next trainer win or item
  received, but never all of the step's own places (the one reached least stays); "here" and
  "look around" are set aside after 40 decisions in one visit; a destination blocked 3 times is
  dropped;
- water or a tree where the field move did nothing (no prompt answered, no move, no words)
  counts as a failed exit; a waterfall climbed on this visit is not offered again on it;
- an action taken six times in a row from two spots in turn is set aside on the visit for 60
  decisions, never when it is the only way on (an exit, water, a whirlpool, a waterfall);
- going between two maps by the same exit out of each, eight times, sets the exit back aside
  on the map for 60 decisions, but never a map's only way out; walking on to a destination
  that only goes between two maps stops for the step;
- "look around" on one map is set aside after 100 decisions on one step, over all visits, until
  the next trainer win or item received;
- grass is not offered after 30 grass choices in a row;
- when every action is set aside, the one done least lately is taken
  (`rule_all_set_aside_least_used`); when nothing offered serves the destination, Bobcat's top
  non-grass action is taken (`rule_no_action_serves_destination`).
- After a trainer win, the talked, failed-exit and cut-short memory of that map is cleared.
- On a gym leader's step the leader is never set aside, and talking to the leader serves any
  destination.

**Answers the harness replaces or carries on:**

- yes/no: when the same prompt got the same answer 5 times in the last 30, the other answer
  is carried out (`yes_no_flipped`; the log row keeps Bobcat's answer); a field move's prompt
  (Surf, Waterfall, Strength, Cut, Whirlpool) answered yes is never flipped, nor a switch's
  (the Goldenrod switch room's);
- 20 menus in a row without an overworld answer, or the same menu 10 times in a row, are
  backed out of (`menu_run_backed_out`, `same_menu_backed_out`); the same answer to the
  same question 100 times in a row, or 60 menu answers with at most 4 different ones, too
  (`same_answer_backed_out`); a backout leaves every menu for good: B, and on a PC's first
  menu its "스위치를 끄다";
- a PC's menus are worked only by the deposit action; one left open otherwise is switched off,
  not answered line by line;
- the last net: 300 answers in a row with nothing in the game changed (place, tile, money,
  badges, the guide's step, the party's levels, HP and PP, the bag, the foe's HP) leave every
  menu and B out, and the history says so;
- a screen with no question for 20,000 frames: B, then START+A, then A (`watchdog_backed_out`);
  36,000 frames (ten game minutes) with no question: B six times, logged with a save in
  `errors.log` (`run.py`);
- in battle, a party screen that stays after B four times is a send-out: one that can fight
  goes; a pick that brings the same screen back did not go out (it had fainted) and is not
  offered again; a forced switch with no option left sends any Pokémon still standing;
- the Hall of Fame and the credits are waited through with A, not asked about;
- a chosen exit, talk or sign cut short by a battle or a dialog is carried on up to 5 times
  without asking (`intent_resumes`);
- an exit to a town serves a destination in that town (a building or floor there) when the
  player is not in the town;
- after arriving at the chosen place, when "do the step here" is offered it is the destination
  for the next 5 decisions; "do the step here" is offered in a place the step names, and on a
  floor of a building it names only when it does not name other floors of it instead;
- the destination question is not asked again while the kept one is still offered and nothing
  changed, for up to 15 decisions; but from the seventh chapter (six badges) on, when Bobcat's top
  action, at 0.5 or more, does not serve the destination (kept or just chosen), the action is taken
  and the destination is asked next time;
- after a switch in battle, the next 2 turns are fought (no switching);
- a battle action chosen 8 times in a row with nothing changing (the same two Pokémon, their
  HP, our PP) is set aside for that battle, and a Pokémon the game says is already out is not
  offered again in it;
- when every move with PP has been taken for refused (a lost turn looks the same as Disable),
  they are offered again; the first move, which the game turns into Struggle, only when no move
  has PP.

**What the game allows but is not offered:**

- the step's gym leader while one of the party has fainted, for 60 decisions at most;
- medicine outside battle that did not change the Pokémon's HP, for 300 decisions;
- a shop's clerk while its buy line is set aside (above);
- selling; the buy line of a shop on a map after 3 visits without buying and with the same
  money, for 150 decisions (and the shop as a destination meanwhile); items that cost more than the money had when the game said so, in
  that shop visit;
- running after 3 failed tries in a battle, or from a foe the guide's step says to beat;
- a move with no PP, a move the game refused (Disable), a move the game said had no effect on
  this kind of foe (unless every move left is one); switching after the game refused it;
- healing items at full HP; an item the bag menu did not find twice in a row, for the rest of
  that battle; with a guide, balls for a wild Pokémon the step does not name, and any ball with six
  in the party on a step that teaches an HM (otherwise balls are offered with six in the party too:
  the caught one goes to the PC's box);
- the PC deposit, except when the step says to make room (맡겨) or to catch with a full party;
- HM moves in the forget list (also when the game's own list comes as a plain menu); the
  link-club floor of Pokémon Centers;
- an HM to a Pokémon that cannot learn it, read from the ROM's TM/HM list for its species, or
  one whose teach went wrong three times; an HM to a Pokémon that declined to learn it on this
  step; an HM tried five times on one step without anyone learning it; "do the step here" in a
  place the step says to go through.

**An HM Bobcat chose to teach is taught:** its learn prompt offers only which move to forget.

**Asked on its own:** when the guide's step says to teach an HM the bag holds and someone
may learn it, Bobcat is asked a Noul, at most once every 20 decisions per HM, whether to teach it
now (`teach_now`), unless no one can learn it; at 0.5 or more the teach is carried out and
Bobcat picks the Pokémon. Teaching also serves any destination, being done in place. In a cave
the step names as the place to catch something, walking its floor (off its ladders) is an
action, as grass is elsewhere.

**Done without asking:** the intro script and the default names (골드, 실버); declining
nicknames; confirming a purchase, a toss or an HM teach Bobcat chose; throwing the ball
Bobcat picked when its catch Noul is 0.5 or more; working the menus, paths, PC screens and the
Pokégear radio's knob that carry out a choice; closing a menu nobody opened.

**The guide's steps:** steps only move forward, at most three per look. A step whose end the
game records is turned on its facts without asking: an event flag (Jasmine's talk at the
lighthouse, Lance's request at the Lake of Rage, the Mahogany shop's stairs uncovered, Snorlax fought, Blue spoken to on Cinnabar, Oak's permit for Mt. Silver, Ho-Oh),
a Pokégear card, an item to receive or hand over, an HM held or taught, a catch, a win, the
Hall of Fame, a full heal, five or more balls in the pocket (the ball steps), or a place first
entered on this step. A step whose facts hold is also turned when the player stands where
only a later step of the chapter names. A training step ("레벨이 가장 높은 셋이 모두 레벨 26 이상")
is turned on the party's levels, and a step to grow the party ("파티의 포켓몬이 다섯 마리 이상") on
its size.
Only a step with nothing to check (talk to someone)
is asked as a Noul, turned at 0.8; Bobcat is asked again after a new story dialog, a trainer
win, 150 decisions, or on first entering, on this step, a place the step names. An optional step, one the story does not need (a catch, stocking up
on balls, training), is left behind after 1,200 decisions on it (a training step after 300, a ball
step after 300), or at once when the Pokémon its balls are for is in the party, when the balls
it wants cannot be bought (under 200), or when a catch has no ball and no money for one, and the history says so;
a catch left behind comes back at the next chapter's start. A catch for an HM learner (the step
teaches an HM, or a catch step says its Pokémon learns Surf, Whirlpool or Waterfall) is never left
behind; a ball step that names such a Pokémon still is. An item a step hands over also counts as
had when the game's flag for it is set (the Power Plant's part, flag 201), and the ship's lazy
sailor and the captain's granddaughter steps end with the game's own flags (51, 50).
Every decision count the rules keep (a shop set aside until, a set-aside's end, the last look at
the guide) runs on one clock that goes on across saves. An item a step says to use (쓴다) is advice, not a fact to hold. A step
is not turned while a fact it names is false: an item or HM it names is not held (never a ball:
"몬스터볼" is also what an item on the ground looks like) (or given away when
the step says to give it), a place it ends at was never visited, a trainer it names was not
beaten (or not all of them, for "모두"), a wild Pokémon it says to catch is not in the party
and none of the other species its sentence names is either (any Water type counts for the
Slowpoke step), a person it says to find was never heard, the
party was not fully healed during a healing step, the Hall of Fame was not entered (the Elite
Four's step), a win it names was not where and when its sentence says (the place or a floor
of it), an item it says was handed over was never held, an event flag it names is not set. A
gym leader's step ends only with the badge, which opens the next chapter; a badge count lower
than the chapter's is a misread (a blackout's fade reads 0) and opens nothing. A step of the
closed chapter that names an HM the bag does not hold, or a catch not yet made, is carried
over before the new chapter's first step.

## Running

```sh
export POKEMON_ROM=/path/to/your/pokemon-gold-korean.gbc
export BOBCAT_URL=http://127.0.0.1:8000       # a Bobcat server
python -m demos.pokemon.intro --out bedroom.state
python -m demos.pokemon.run --start bedroom.state --policy gpu-split \
    --walkthrough demos/pokemon/walkthrough.ko.txt --decisions 200000 --ticks 100000000 \
    --save-every 100 --record out/frames --out out
python -m demos.pokemon.ledger --run out --states
```

A game of a batch is that command with `--stop-at-badges 16`; the control run is the same
command with `--policy random`. A game that made thousands of decisions on one guide step
without progress was stopped by hand and counted as not finished.

**Continuing from a save.** Before the batches, games that stalled on a harness gap were fixed
and went on from their last save (`dNNNNNN.state` and `dNNNNNN.memory.pkl`, every 100
decisions): `--start` and `--resume` the save, with `--frames-start` set to the frame count of
its last decision so the game clock and the video stay one line. `tools/patch_save.py` writes a
copy of a save whose guide step is replaced by the step's new wording; the game itself is not
touched. No game in the batches or the recordings was continued.

**The video** of a recorded game (the recorded frames are not published: they are the game's
screen). `--lang en` draws the dashboard in English:

```sh
python -m demos.pokemon.video_tui --run out --font-dir fonts/ --every 1 --fps 15 --out pokemon.mp4
```

## Results

**`results/batches/`**: `batches.json` is the post's table (made by `tools/batch_numbers.py`):
for each batch its commit, the games that won sixteen badges and their game hours, and for every
game its decisions, input tokens, badges and, for a game that stalled, the guide step, place and
decisions on that step where it stopped. Beside it is each of the forty games' `run.log` as the
run wrote it (`fyNN-13803fe` is batch A's game NN, `fzNN-6c233f1` batch B's).

**`results/runs/`** holds decision logs, gzipped. Each `decisions.jsonl.gz` has one row per
decision: its kind, the request Bobcat was sent, every option with Bobcat's probability and the
buttons that carry it out, what was carried out, and `decided` (Bobcat or the rule that set its
top choice aside). Rows of kind `journey` would be exits the harness walked on to a destination
Bobcat chose; there are none at this commit.

| Directory | What it is |
|---|---|
| `rec03-6c233f1/` | the recorded game in the post's videos (the first of the three to finish) |
| `rec01-6c233f1/`, `rec02-6c233f1/` | the other two recorded games |
| `ctl01-6c233f1/` | the random control: every Choice drawn uniformly, from the same new game |
| `fy07-13803fe/`, `fy11-13803fe/`, `fy15-13803fe/` | batch A's three games that stalled |
| `fz02-6c233f1/`, `fz14-6c233f1/`, `fz20-6c233f1/` | batch B's three games that stalled |

The recorded games and the control have their `run.log` beside the log. The other thirty-four
batch games' decision logs are not in this set (about 2 GB uncompressed); their run logs are.

**`results/ledgers/`** holds `ledger.py`'s output for the recorded game (`part1.json`) and the
control (`control.json`), the counts read from the game's own words (`extras.json`,
`tools/chain_stats.py`: battles lost, trainer wins, Red, Ho-Oh, badge times), and the post's
numbers (`numbers.json`, `post_numbers.py`).
