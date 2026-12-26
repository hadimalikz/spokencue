"""Draw a short clip whose words pop in as they are spoken. Needs Pillow.

    python examples/draw_frames.py examples/two_takes/take1.json out.gif

Any drawing library works the same way: every frame asks "how far along is this at time t?".
"""

import sys

from PIL import Image, ImageDraw, ImageFont

from spokencue import Transcript, progress

FPS = 25
WIDTH, HEIGHT = 720, 160


def frame(words, t):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#101820")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(26)
    x = 24.0
    for w in words:
        shown = progress(t, w.start, 0.25, "back")
        if shown > 0:
            now = w.start <= t < w.end
            y = HEIGHT / 2 + 40 * (1 - shown)
            draw.text((x, y), w.text, font=font, anchor="lm", fill="#FFC23D" if now else "white")
        x += draw.textlength(w.text + " ", font=font)
    return image


def main(transcript, output):
    words = Transcript.load(transcript).words
    count = int((words[-1].end + 0.8) * FPS)
    frames = [frame(words, i / FPS) for i in range(count)]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0)
    print(f"{output}: {count} frames")


if __name__ == "__main__":
    main(*sys.argv[1:3])
