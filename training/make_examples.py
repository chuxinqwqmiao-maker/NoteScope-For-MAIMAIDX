"""Make deterministic synthetic label and image fixtures from the bundled OFL font.
No database or recording is read. Run this only against a new directory.
SPDX-License-Identifier: AGPL-3.0-only
"""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
import zlib

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['CRITICAL_PERFECT', 'PERFECT', 'GREAT', 'GOOD', 'MISS']
COLORS = ['#fff3af', '#ffae5a', '#ff91d9', '#95f1b2', '#c1c9d5']
PALETTE = ['#102b37', '#291f48', '#203451', '#302830', '#25342e', '#232b43']


def make(folder, *, portable=False):
    font = zlib.decompress(base64.b64decode((ROOT/'app/Codex/plugins/notescope/Nunito.b64').read_bytes()))
    rng = random.Random(341)
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    for group, background in enumerate(PALETTE):
        part = 'train' if group < 4 else 'val'
        for branch in ('labels', 'images'):
            (folder/branch/part).mkdir(parents=True, exist_ok=True)
        for cls, label in enumerate(LABELS+['BACKGROUND']):
            number = len(records)+1
            stem = f'{number:08d}'
            img = Image.new('RGB', (180, 140), background)
            canvas = ImageDraw.Draw(img)
            for i in range(16):
                cx, cy = rng.randrange(180), rng.randrange(140)
                size = rng.randrange(3, 32)
                canvas.ellipse((cx-size,cy-size,cx+size,cy+size), outline='#4a5972', width=1)
            line = ''
            if cls < len(LABELS):
                text = label.replace('_',' ')
                size = rng.randint(17,25)
                while True:
                    # Some Linux builds enable RAQM by default. Use the same
                    # Latin label layout for all platforms and keep pixel checks strict.
                    face = ImageFont.truetype(io.BytesIO(font), size, layout_engine=ImageFont.Layout.BASIC)
                    rect = canvas.textbbox((0,0),text,font=face,stroke_width=1)
                    if rect[2]-rect[0] <= 161:
                        break
                    size -= 1
                layer = Image.new('L', img.size, 0)
                ink = ImageDraw.Draw(layer)
                x = rng.randint(6, 174-(rect[2]-rect[0]))-rect[0]
                y = rng.randint(28,91)-rect[1]
                ink.text((x,y),text,fill=255,font=face,stroke_width=1)
                left,top,right,bottom = layer.getbbox()
                canvas.text((x,y),text,font=face,fill=COLORS[cls],stroke_width=1,stroke_fill='#0c0e26')
                xywh = [(left+right)/360, (top+bottom)/280, (right-left)/180, (bottom-top)/140]
                line = str(cls)+' '+' '.join(f'{v:.8f}' for v in xywh)+'\n'
            # PNG pixels only, no file timestamps, EXIF or source paths.
            image_path = folder/'images'/part/(stem+'.png')
            label_path = folder/'labels'/part/(stem+'.txt')
            img.save(image_path, format='PNG', optimize=False)
            label_path.write_bytes(line.encode('ascii'))
            records.append(dict(image=stem, split=part, source=f'synthetic-{group+1}',
                                grade=label, synthetic=True, sha256=sha256(image_path.read_bytes()).hexdigest(),
                                label_sha256=sha256(label_path.read_bytes()).hexdigest()))
    config = dict(path='.' if portable else str(folder.resolve()), train='images/train',
                  val='images/val', nc=5, names=LABELS)
    (folder/'data.yaml').write_text(json.dumps(config, indent=2)+'\n', 'utf8', newline='\n')
    (folder/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records), 'utf8', newline='\n')
    print('36 synthetic fixtures. For format verification only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成五类判定与背景的纯合成示例。')
    parser.add_argument('new_directory', type=Path)
    args = parser.parse_args()
    make(args.new_directory)
    sys.path.insert(0,str(ROOT/'app/Codex/plugins/notescope'))
    import studio
    studio.check_split(args.new_directory.resolve())
