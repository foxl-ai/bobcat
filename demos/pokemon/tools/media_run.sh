#!/bin/bash
# media_run.sh RUN CONTROL USD_PER_HOUR: the media of one recorded game played from a new game at one commit
# (no continuation), on the host: its ledger and the control's, the post's numbers, the highlight clips and
# reel, the blog's eight clips with posters, the hero (Red when beaten, else the sixteenth badge) as mp4, gif
# and poster, the whole game in 60 seconds, a thumbnail, and the full video of every recorded frame in 12
# slices (ONLY=clips: all but the full video). LANGV=en: the dashboard in English, into a -en directory.
# RUN and CONTROL are out/ directory names (NAME-COMMIT); USD_PER_HOUR is the GPU's rental rate.
set -e
RUN=$1; CONTROL=$2; RATE=$3
cd /opt/pokemon/src; export PYTHONPATH=/opt/pokemon/src POKEMON_ROM=/opt/pokemon/game.gbc
O=/opt/pokemon/out; L=/opt/pokemon/ledgers/$RUN; M=/opt/pokemon/media-$RUN${LANGV:+-$LANGV}
mkdir -p $L $M/clips $M/slices $M/web
LANGARG=${LANGV:+--lang $LANGV}
PY=/opt/pokemon/venv/bin/python
COMMIT=${RUN##*-}
# the numbers: once per run (the language does not change them)
if [ ! -s $L/numbers.json ]; then
  $PY -m demos.pokemon.ledger --run $O/$RUN --states --out $L/part1.json > /dev/null
  $PY -m demos.pokemon.ledger --run $O/$CONTROL --states --out $L/control.json > /dev/null
  (cd $O && $PY /opt/pokemon/src/demos/pokemon/tools/chain_stats.py $L/extras.json $RUN > $L/chain_stats.log)
  FRAMES=$($PY -c "
import json, sys
last = 0
for line in open(sys.argv[1]):
    try: last = json.loads(line).get('frames') or last
    except ValueError: pass
print(last)" $O/$RUN/decisions.jsonl)
  $PY -m demos.pokemon.post_numbers --final $L/part1.json --control $L/control.json --commit $COMMIT \
    --gpu-usd-per-hour $RATE --frames $FRAMES --party $O/$RUN/end.state --extras $L/extras.json --out $L/numbers.json > /dev/null
fi
(cd $O && $PY /opt/pokemon/src/demos/pokemon/tools/highlights.py $M/clips.json $RUN > $M/highlights.log)
(cd $O && $PY /opt/pokemon/src/demos/pokemon/tools/chapters.py 1 15 $RUN > $M/full-every-frame-chapters.txt)
echo "numbers and clips listed $(date -u)"
# the full video: every recorded frame (one a game second) at 15 a second, in 12 slices
[ "$ONLY" = clips ] || for k in $(seq 1 12); do
  nice -n 15 $PY -m demos.pokemon.video_tui --run $O/$RUN $LANGARG --font-dir /opt/pokemon/fonts --every 1 --fps 15 --crf 24 \
    --slice $k/12 --out $M/slices/full-$k.mp4 > $M/slices/full-$k.log 2>&1 &
done
# the clips, eight at a time
$PY - "$M" "--run $O/$RUN $LANGARG" <<'PY'
import json, subprocess, sys, shlex
from concurrent.futures import ThreadPoolExecutor
m, r = sys.argv[1], shlex.split(sys.argv[2])
clips = json.load(open(f'{m}/clips.json'))
def go(c):
    cmd = ['nice', '-n', '10', '/opt/pokemon/venv/bin/python', '-m', 'demos.pokemon.video_tui', *r, '--font-dir', '/opt/pokemon/fonts',
           '--from-frame', str(c['from_frame']), '--to-frame', str(c['to_frame']), '--every', str(c['every']),
           '--fps', str(c.get('fps', 30)), '--crf', '20', '--out', f"{m}/clips/{c['key']}.mp4"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode
with ThreadPoolExecutor(8) as ex:
    print('clips', list(ex.map(go, clips)), flush=True)
PY
$PY /opt/pokemon/src/demos/pokemon/tools/reel.py $M/clips.json $M/clips $L/numbers.json /opt/pokemon/fonts $M/highlights.mp4
# the blog's clips: 1280x720, pixels kept, and a poster from 60% in (a moment the game did not reach is skipped)
web() {  # CLIP NAME
  [ -s $M/clips/$1.mp4 ] || { echo "no clip $1"; return 0; }
  local d; d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $M/clips/$1.mp4)
  ffmpeg -y -loglevel error -i $M/clips/$1.mp4 -vf scale=1280:720:flags=neighbor -c:v libx264 -crf 27 -preset slow \
    -pix_fmt yuv420p -movflags +faststart -an $M/web/bobcat-pokemon-hl-$2.mp4
  ffmpeg -y -loglevel error -ss $(python3 -c "print($d * 0.6)") -i $M/clips/$1.mp4 -frames:v 1 \
    -vf scale=1280:720:flags=neighbor $M/web/bobcat-pokemon-hl-$2.webp
}
for x in badge1:falkner badge3:whitney badge8:clair e4-목호:lance snorlax:snorlax badge16:blue red:red ho-oh:ho-oh; do
  web ${x%%:*} ${x##*:}
done
# the hero: Red when the game beat him, else the sixteenth badge; the last 12 seconds, as mp4, gif and poster
H=red; [ -s $M/clips/red.mp4 ] || H=badge16
d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $M/clips/$H.mp4)
s=$(python3 -c "print(max(0, $d - 12))")
ffmpeg -y -loglevel error -ss $s -i $M/clips/$H.mp4 -vf scale=1280:720:flags=neighbor -c:v libx264 -crf 28 -preset slow \
  -pix_fmt yuv420p -movflags +faststart -an $M/web/hero.mp4
ffmpeg -y -loglevel error -ss $s -i $M/clips/$H.mp4 -vf "fps=8,scale=640:360:flags=neighbor,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none" \
  $M/web/hero.gif
ffmpeg -y -loglevel error -sseof -1 -i $M/web/hero.mp4 -frames:v 1 $M/web/hero-poster.webp
ffmpeg -y -loglevel error -sseof -1 -i $M/clips/$H.mp4 -frames:v 1 -vf scale=1280:720:flags=neighbor $M/youtube-thumbnail.png
echo "hero from $H" > $M/web/hero.txt
# the whole game in 60 seconds at 10 frames a second: every N-th recorded frame for 600 frames
N=$($PY -c "import sys, pathlib; n = len(list(pathlib.Path(sys.argv[1]).glob('*.png'))) or 1; print(max(1, n // 600))" $O/$RUN/frames)
nice -n 5 $PY -m demos.pokemon.video_tui --run $O/$RUN $LANGARG --font-dir /opt/pokemon/fonts --every $N --fps 10 --crf 20 \
  --out $M/run-60s-full.mp4 > $M/run-60s.log 2>&1
ffmpeg -y -loglevel error -i $M/run-60s-full.mp4 -vf scale=1280:720:flags=neighbor -c:v libx264 -crf 30 -preset slow \
  -pix_fmt yuv420p -movflags +faststart -an $M/web/run-60s.mp4
ffmpeg -y -loglevel error -ss 40 -i $M/web/run-60s.mp4 -frames:v 1 $M/web/run-60s-poster.webp
echo "clips, reel, hero and 60 s done $(date -u)"
[ "$ONLY" = clips ] && exit 0
wait
ls $M/slices/full-*.mp4 | sort -t- -k2 -n | sed "s|^|file '|; s|$|'|" > $M/slices/list.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i $M/slices/list.txt -c copy -movflags +faststart $M/full-every-frame.mp4
echo "full done $(date -u)"
