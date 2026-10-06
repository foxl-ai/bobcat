# reel.py CLIPS_JSON CLIP_DIR NUMBERS_JSON FONT_DIR OUT: the highlights reel. A title card in the
# dashboard's pixel font before each clip (video_tui's renders of highlights.py's moments), an opening
# and a closing card, joined into one video. Every number on a card is read from the run's numbers.
import json, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

clips = json.loads(Path(sys.argv[1]).read_text()); clip_dir = Path(sys.argv[2])
N = json.loads(Path(sys.argv[3]).read_text()); fonts = Path(sys.argv[4]); out = Path(sys.argv[5])
W, H = 1920, 1080
BG, BORDER, DIM, TEXT, YELLOW, PINK = (11, 13, 16), (58, 63, 75), (120, 126, 140), (226, 230, 236), (245, 197, 66), (255, 130, 190)
EN = {'비상': 'Falkner', '호일': 'Bugsy', '꼭두': 'Whitney', '유빈': 'Morty', '사도': 'Chuck', '규리': 'Jasmine',
      '류옹': 'Pryce', '이향': 'Clair', '일목': 'Will', '독수': 'Koga', '시바': 'Bruno', '카렌': 'Karen', '목호': 'Lance',
      '마티스': 'Lt. Surge', '초련': 'Sabrina', '민화': 'Erika', '도희': 'Janine', '이슬': 'Misty', '웅': 'Brock',
      '강연': 'Blaine', '그린': 'Blue', '레드': 'Red'}
ImageDraw.ImageDraw.fontmode = '1'
big = ImageFont.truetype(str(fonts / 'Galmuri11.ttf'), 72)
mid = ImageFont.truetype(str(fonts / 'Galmuri11.ttf'), 48)
small = ImageFont.truetype(str(fonts / 'Galmuri11.ttf'), 36)


def card(lines, path):
    """lines: (text, font, colour), centred, inside a pixel frame."""
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    for k in range(4):  # a stepped frame, as the dashboard's boxes
        d.rectangle([60 + 6 * k, 60 + 6 * k, W - 61 - 6 * k, H - 61 - 6 * k], outline=BORDER if k % 2 else DIM, width=3)
    total = sum(f.size + 28 for _, f, _ in lines); y = (H - total) // 2
    for text, f, colour in lines:
        w = d.textlength(text, font=f); d.text(((W - w) // 2, y), text, font=f, fill=colour); y += f.size + 28
    im.save(path)


def title(c):
    who = c['who'].split()[-1]
    if c['key'].startswith('badge'):
        return [(f"배지 {c['badge']} · {c['who']}", big, YELLOW), (f"Badge {c['badge']} · {EN.get(who, who)}", mid, TEXT)]
    if c['key'].startswith('e4-'):
        en = 'Champion' if '챔피언' in c['who'] else 'Elite Four'
        return [(c['who'], big, YELLOW), (f"{en} · {EN.get(who, who)}", mid, TEXT)]
    names = {'hall-of-fame': ('전당 등록', 'The Hall of Fame'), 'snorlax': ('포켓기어 라디오로 잠만보를 깨운다', 'The radio wakes Snorlax'),
             'red': ('은빛 산 · 레드', 'Mt. Silver · Red'), 'ho-oh': ('방울탑 옥상 · 칠색조', 'Tin Tower · Ho-Oh')}
    ko, en = names.get(c['key'], (c['who'], c['who']))
    return [(ko, big, PINK if c['key'] in ('red', 'ho-oh') else YELLOW), (en, mid, TEXT)]


def clip_of(png, seconds, path):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-i', str(png), '-t', str(seconds), '-r', '30',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', str(path)], check=True)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); seq = []
    card([('BOBCAT PLAYS POKéMON GOLD', big, YELLOW), ('포켓몬스터 금 · 하이라이트', mid, TEXT),
          ('모든 선택은 선택지마다 확률 하나를 돌려주는 판단입니다', small, DIM),
          ('every choice is a typed answer: one probability per option', small, DIM)], tmp / 'open.png')
    clip_of(tmp / 'open.png', 3, tmp / 'open.mp4'); seq.append(tmp / 'open.mp4')
    for c in clips:
        if not (clip_dir / f"{c['key']}.mp4").exists():
            continue
        card(title(c) + [(f"게임 시간 {c['game_time']} · game time", small, DIM)], tmp / f"{c['key']}.png")
        clip_of(tmp / f"{c['key']}.png", 1.6, tmp / f"{c['key']}-card.mp4")
        seq += [tmp / f"{c['key']}-card.mp4", clip_dir / f"{c['key']}.mp4"]
    X = N.get('extras', {})
    card([(f"배지 {N['badges']}개 · 레드 · 칠색조", big, YELLOW),
          (f"{N['decisions']:,} decisions · {N['hours']} h on one GPU", mid, TEXT),
          (f"전당 등록 {X.get('hallOfFameEntries', '')}번 · 진 전투 {X.get('blackouts', '')}번", small, DIM)
          if X.get('hallOfFameEntries') else (f"진 전투 {X.get('blackouts', '')}번", small, DIM),
          ('foxl.ai/blog/bobcat-plays-pokemon-gold', small, DIM)], tmp / 'close.png')
    clip_of(tmp / 'close.png', 4, tmp / 'close.mp4'); seq.append(tmp / 'close.mp4')
    (tmp / 'list.txt').write_text(''.join(f"file '{p}'\n" for p in seq))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(tmp / 'list.txt'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', '-r', '30',
                    '-movflags', '+faststart', str(out)], check=True)
    print('reel', out, len(seq), 'pieces')
