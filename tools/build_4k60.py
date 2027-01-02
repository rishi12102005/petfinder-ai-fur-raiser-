"""Assemble the 3840x2160, 60 fps demo video from the clips made by record_4k60.mjs.

Narration, script and captions come from build_prompt_exact_30fps.py, so there is one script.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys

from faster_whisper import WhisperModel
from PIL import Image, ImageDraw

import build_prompt_exact_30fps as base

FPS = 60
CLIPS = base.ROOT / "data" / "demo-build" / "live_4k"
WORK = base.ROOT / "data" / "demo-build" / "work_4k"
OUT = base.ROOT / "submission" / "media" / "walkthrough.mp4"
AUDIO_ARGS = ["-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-ac", "2"]
VIDEO_ARGS = ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "22", "-b:v", "0",
              "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "60000"]
LOUD = "adelay=200:all=1,loudnorm=I=-16:TP=-1.5:LRA=11,apad"


def ease(k: float) -> float:
    k = min(1.0, max(0.0, k))
    return 1 - (1 - k) ** 3


def centred(dr, y, text, font, fill):
    dr.text(((3840 - dr.textlength(text, font=font)) / 2, y), text, font=font, fill=fill)


def title_card(lines, rise: float) -> Image.Image:
    """lines: (top, text, font, colour) on the 3840x2160 canvas; they settle upwards as rise goes 0..1."""
    im = Image.new("RGB", (3840, 2160), base.BG)
    dr = ImageDraw.Draw(im)
    for n, (y, text, font, fill) in enumerate(lines):
        k = ease(rise * 1.4 - n * 0.12)
        colour = tuple(round(b + (f - b) * k) for f, b in zip(fill, base.BG))
        centred(dr, y + round(60 * (1 - k)), text, font, colour)
    return im


def chart_frame(grown: list[float]) -> Image.Image:
    """grown: how far each of the four bars and the note have appeared, 0..1."""
    im = Image.new("RGB", (3840, 1920), base.BG)
    dr = ImageDraw.Draw(im)
    dr.text((280, 216), "Long-stay risk ROC-AUC (unseen rescuers)", font=base.f_s(112), fill=base.CREAM)
    dr.text((280, 368), "Tested on 12,760 past listings  •  grouped so no rescuer is in both train and test",
            font=base.f_r(52), fill=base.MUTED)
    rows = [
        ("LightGBM + text blend", 0.694, "0.694", base.MINT, 580),
        ("Logistic regression", 0.674, "0.674", (120, 168, 152), 830),
        ("Guessing (baseline)", 0.500, "~0.50", (92, 128, 118), 1080),
        ("Adding the photo", 0.719, "0.719", base.AMBER, 1330),
    ]
    left, width = 1040, 2120
    for (label, value, text, colour, y), k in zip(rows, [grown[0], grown[1], grown[2], grown[4]]):
        dr.text((280, y + 24), label, font=base.f_b(56), fill=base.CREAM)
        dr.rounded_rectangle((left, y, left + width, y + 132), radius=28, fill=(14, 54, 48))
        if k <= 0:
            continue
        bar = max(56, round(width * max(0.06, (value - 0.40) / 0.40) * ease(k)))
        dr.rounded_rectangle((left, y, left + bar, y + 132), radius=28, fill=colour)
        dr.text((left + bar + 52, y + 20), text, font=base.f_s(76), fill=colour)
    if grown[3] > 0:
        dr.text((280, 1590), "Calibration error: about 0.01   |   Axis starts at 0.40 to highlight differences.",
                font=base.f_r(48), fill=base.MINT)
    return im


def push_in(im: Image.Image, k: float) -> Image.Image:
    """A slow sub-pixel zoom, so a card never sits still."""
    z = 1 + 0.05 * k
    cx, cy = im.width / 2, im.height / 2
    return im.transform(im.size, Image.Transform.AFFINE, (1 / z, 0, cx - cx / z, 0, 1 / z, cy - cy / z),
                        resample=Image.Resampling.BICUBIC, fillcolor=base.BG)


def frames_to_video(frames, path, extra_in, vf, dur):
    """Pipe PIL frames to ffmpeg."""
    size = None
    proc = None
    for im in frames:
        if proc is None:
            size = im.size
            proc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{size[0]}x{size[1]}", "-framerate", str(FPS), "-i", "-", *extra_in,
                 "-vf", vf, "-af", LOUD if "-af" not in extra_in else "anull", "-t", f"{dur:.2f}",
                 *VIDEO_ARGS, *AUDIO_ARGS, str(path)],
                stdin=subprocess.PIPE,
            )
        try:
            proc.stdin.write(im.tobytes())
        except (BrokenPipeError, OSError):
            break
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path.name}")


def band(ass) -> str:
    esc = str(ass).replace("\\", "/").replace(":", "\\:")
    return f"drawbox=x=0:y=1920:w=3840:h=4:color=0x1D5A4F:t=fill,subtitles='{esc}',format=yuv420p"


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    asyncio.run(base.synth_all())
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    parts = []
    total = 0.0

    intro = WORK / "intro.mp4"
    intro_lines = [(780, "Rumahward", base.f_s(230), base.CREAM),
                   (1090, "Care for the way home.", base.f_s(110), base.AMBER),
                   (1300, "PetFinder.my - AI Fur Good entry", base.f_r(60), base.MUTED)]
    length = 2.4
    frames_to_video((title_card(intro_lines, i / (FPS * 0.9)) for i in range(round(length * FPS))), intro,
                    ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-af", "anull"],
                    f"fade=t=out:st={length - 0.3}:d=0.3,format=yuv420p", length)
    parts.append(intro)
    total += length

    for i, (name, kind, label, speech) in enumerate(base.SCENES):
        own = base.ROOT / "data" / "demo-build" / "own_voice" / f"v_{i:02d}.wav"  # your recording wins
        mp3 = own if own.exists() else base.AUDIO / f"v_{i:02d}.mp3"
        dur = round(base.ffprobe_dur(mp3) + (1.6 if kind == "end" else 0.55), 2)
        ass = WORK / f"sub_{i:02d}.ass"
        words = base.write_band_ass(model, mp3, speech, label, ass, dur)
        part = WORK / f"part_{i:02d}.mp4"
        count = round(dur * FPS)

        if kind == "end":
            lines = [
                (560, "Rumahward.", base.f_s(168), base.CREAM),
                (790, "Care for the way home.", base.f_s(92), base.AMBER),
                (930, "One link from a care need to a receipt.", base.f_r(64), base.CREAM),
                (1170, "live site: rumahward.pages.dev  |  code: github.com/rishi12102005/petfinder-ai-fur-raiser-",
                 base.f_r(56), base.MUTED),
                (1282, "notebook: kaggle.com/code/rishirajasekhar/rumahward-model", base.f_r(56), base.MUTED),
                (1394, "All pets are fictional. No real money moves. Narration: synthetic voice.",
                 base.f_r(56), base.MUTED),
                (1506, "Sample photo: Karen Arnold, CC0 (Wikimedia Commons).", base.f_r(48), base.MUTED),
            ]
            frames_to_video((push_in(title_card(lines, i_ / (FPS * 1.0)), i_ / count) for i_ in range(count)), part,
                            ["-i", str(mp3)], f"fade=t=out:st={dur - 0.5:.2f}:d=0.5,format=yuv420p", dur)
        elif kind == "chart":
            cues = [base.find_word_time(words, needle, dur * share) for needle, share in
                    (("694", 0.36), ("674", 0.50), ("0.5", 0.62), ("0.01", 0.76), ("719", 0.88))]
            cache: dict[tuple, Image.Image] = {}

            def chart():
                for n in range(count):
                    t = n / FPS
                    state = tuple(round(min(1.0, max(0.0, (t - c) / 0.7)), 3) for c in cues)
                    if state not in cache:
                        cache[state] = chart_frame(list(state))
                    yield push_in(cache[state], n / max(1, count - 1))

            frames_to_video(chart(), part, ["-i", str(mp3)], "pad=3840:2160:0:0:color=0x051D1A," + band(ass), dur)
        else:
            clip = CLIPS / f"{name}.mp4"
            if not clip.exists():
                raise FileNotFoundError(clip)
            base.ffmpeg("-filter_threads", "2", "-threads", "2", "-i", str(clip), "-i", str(mp3),  # low memory use
                        "-vf", "pad=3840:2160:(ow-iw)/2:0:color=0x051D1A," + band(ass),
                        "-af", LOUD, "-t", f"{dur:.2f}", *VIDEO_ARGS, *AUDIO_ARGS, str(part))
        parts.append(part)
        total += dur
        print(f"  {name:4s} {dur:6.2f} s", flush=True)

    if total > 178.0:
        sys.exit(f"{total:.1f} s is over the 2:58 limit")
    listing = WORK / "concat.txt"
    listing.write_text("\n".join(f"file '{p.name}'" for p in parts), encoding="utf-8")
    joined = WORK / "walkthrough_4k.mp4"
    base.ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(joined))
    shutil.copyfile(joined, OUT)
    print(f"{OUT}  {OUT.stat().st_size:,} bytes  {base.ffprobe_dur(OUT):.2f} s")


if __name__ == "__main__":
    main()
