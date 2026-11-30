"""Crop the pipeline summary panels down to just their images (no headers/explanatory text)."""
from pathlib import Path
from PIL import Image, ImageDraw

IMG = Path(__file__).resolve().parent.parent / "img"

# panel: (crop box (l, t, r, b), [white-out boxes in original coords])
PANELS = {
    1: ((30, 258, 612, 464), []),
    2: ((8, 95, 594, 500), [(340, 115, 594, 200), (175, 340, 390, 428)]),
    3: ((8, 136, 614, 404), []),
    5: ((6, 123, 616, 526), [(0, 80, 364, 205)]),
}

for n, (box, blanks) in PANELS.items():
    im = Image.open(IMG / f"summary_fig_panel{n}.png").convert("RGBA")
    d = ImageDraw.Draw(im)
    for b in blanks:
        d.rectangle(b, fill=(255, 255, 255, 255))
    im = im.crop(box)
    # trim any remaining uniform white margin
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    from PIL import ImageChops
    diff = ImageChops.difference(im.convert("RGB"), bg.convert("RGB")).convert("L").point(lambda v: 255 if v > 20 else 0)
    bbox = diff.getbbox()
    if bbox:
        pad = 4
        bbox = (max(0, bbox[0]-pad), max(0, bbox[1]-pad), min(im.width, bbox[2]+pad), min(im.height, bbox[3]+pad))
        im = im.crop(bbox)
    out = IMG / f"summary_fig_panel{n}_img.png"
    im.save(out)
    print(out.name, im.size)
