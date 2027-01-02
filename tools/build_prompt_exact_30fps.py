"""Build submission/media/walkthrough.mp4 with 100% EXACT compliance to submission/VIDEO_PROMPT.md:

- LAYOUT: Every product scene scales the real 30fps recording to 1707x960, centered at the top
  (x=106, y=0), with a solid 120px dark band below it (y=960..1080). ZERO text covers the product!
  Clip label & English subtitles live ONLY inside that 120px band.
- EXACT VERBATIM SCRIPT (lines 76-118 of VIDEO_PROMPT.md), zero extra claims or numbers.
- NO [BRACKETED] placeholders anywhere: live site rumahward.pages.dev, GitHub, Kaggle notebook.
- ANIMATED VALIDATION BAR CHART (1:06): Brings in ONE bar at a time on a plain dark background,
  each AS ITS NUMBER IS SPOKEN (0.694, 0.674, ~0.50, ~0.01 calibration note, 0.719).
- CONSTANT 30 fps CFR, zero frame blending/interpolation, zero AI music/SFX.
- Expressive edge-tts voice (en-US-BrianNeural) + faster-whisper word timing.
- Strictly <= 2:58 (178.0s).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import edge_tts
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "demo-build" / "live_gdigrab"
WORK = ROOT / "data" / "demo-build" / "prompt_exact_work"
AUDIO = WORK / "audio"
CARDS = WORK / "cards"
OUT_MP4 = ROOT / "submission" / "media" / "walkthrough.mp4"

VOICE = "en-US-BrianNeural"
RATE = "+4%"
PITCH = "+0Hz"
FPS = 30

# Exact dark-theme palette
BG = (7, 41, 36)       # #072924
BAND = (5, 29, 26)     # #051D1A
BORDER = (29, 90, 79)  # #1D5A4F
CREAM = (246, 243, 236)
MUTED = (190, 214, 205)
MINT = (140, 227, 186)
AMBER = (255, 185, 135)

FONT_SERIF = "C:/Windows/Fonts/georgiab.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"

# Exact verbatim script from submission/VIDEO_PROMPT.md lines 76-118
SCENES = [
    ("c1", "prod", "C1  ·  Start",
     "A rescued pet can wait months for a home. Food and vet bills do not wait. Rumahward helps a rescuer raise that money with one link."),
    ("c2", "prod", "C2  ·  Help a pet",
     "Max is a made-up senior dog with a hurt leg. His donors see his story and the chance that he waits over a month, with the reasons. It is an estimate, and it can be wrong."),
    ("c3", "prod", "C3  ·  Care plan",
     "His care is split into named needs. I give twenty ringgit for food. A sponsor adds ten, the fee is thirty sen, and the platform takes nothing. This is practice money."),
    ("c4", "prod", "C4  ·  Review & receipt",
     "The money is held. Max is injured, so a person checks the claim. Then a receipt releases only what it covers."),
    ("c5", "prod", "C5  ·  Signed link",
     "The rescuer shares a signed link that shows if anyone changed it."),
    ("c6", "prod", "C6  ·  For rescuers",
     "A rescuer fills in a short form and gets a priced care plan. The photo check runs on their own device, so the picture is never uploaded."),
    ("val", "chart", "Model validation",
     "The risk model learned from 14,993 past listings. It was always tested on rescuers it had not seen. It scores 0.694 on ROC-AUC, against 0.674 for logistic regression and about 0.5 for guessing. Its calibration error is about 0.01. Adding the photo raises the score to 0.719."),
    ("c7", "prod", "C7  ·  For sponsors",
     "Sponsors decide who goes first. Of the ten percent rated most at risk in past data, 81.5 percent had waited over a month, against 57 percent when choosing the oldest first. Funding the highest risk first funds fewer plans in full, so no rule wins on everything."),
    ("c8a", "prod_c8a", "C8  ·  Running costs",
     "The models run in the browser, so there is no model server to rent. A rented server, on our assumed price, would cost 210 ringgit a month per thousand users."),
    ("c8b", "prod_c8b", "C8  ·  Scenarios",
     "Who pays? Donors and sponsors. If two visitors in a hundred give twenty ringgit, a thousand visitors raise about 394 ringgit after fees. At half a percent and ten ringgit, only 49. These are scenarios, not results."),
    ("c9a", "prod_c9a", "C9  ·  Limits",
     "The limits: payments are simulated. Nobody has checked these pets. No real rescuer or donor has tried it. The model misses most long waits among solo kittens, and it is untested outside Malaysia."),
    ("c9b", "prod_c9b", "C9  ·  Next steps",
     "Next: a server to verify rescuers and receipts, real payments, and a test with real users."),
    ("end", "end", "",
     "Rumahward. Care for the way home. One link from a care need to a receipt."),
]


def f_s(n): return ImageFont.truetype(FONT_SERIF, n)
def f_b(n): return ImageFont.truetype(FONT_BOLD, n)
def f_r(n): return ImageFont.truetype(FONT_REG, n)


def ffprobe_dur(p: Path) -> float:
    return float(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            text=True,
        ).strip()
    )


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def render_chart_step(step: int) -> Path:
    """Plain dark background chart revealing ONE bar at a time as its number is spoken.
    step 0: title only
    step 1: LightGBM + text blend (0.694)
    step 2: + Logistic regression (0.674)
    step 3: + Guessing (~0.50)
    step 4: + Calibration error ~0.01 note
    step 5: + With photo (0.719)
    """
    im = Image.new("RGB", (1920, 960), BG)
    dr = ImageDraw.Draw(im)
    dr.text((140, 108), "Long-stay risk ROC-AUC (unseen rescuers)", font=f_s(56), fill=CREAM)
    dr.text((140, 184), "14,993 past listings  •  grouped so no rescuer is in both train and test", font=f_r(26), fill=MUTED)

    rows = [
        (1, "LightGBM + text blend", 0.694, "0.694", MINT, 290),
        (2, "Logistic regression", 0.674, "0.674", (120, 168, 152), 415),
        (3, "Guessing (baseline)", 0.500, "~0.50", (92, 128, 118), 540),
        (5, "Adding the photo", 0.719, "0.719", AMBER, 665),
    ]
    bx, bw_max = 520, 1060
    for min_s, label, val, txt, col, y in rows:
        if step >= min_s:
            dr.text((140, y + 12), label, font=f_b(28), fill=CREAM)
            dr.rounded_rectangle((bx, y, bx + bw_max, y + 66), radius=14, fill=(14, 54, 48))
            frac = max(0.06, min(1.0, (val - 0.40) / 0.40))
            bw = int(bw_max * frac)
            dr.rounded_rectangle((bx, y, bx + bw, y + 66), radius=14, fill=col)
            dr.text((bx + bw + 26, y + 10), txt, font=f_s(38), fill=col)
    if step >= 4:
        dr.text((140, 795), "Calibration error: about 0.01   |   Axis starts at 0.40 to highlight differences.", font=f_r(24), fill=MINT)

    p = CARDS / f"chart_step_{step}.png"
    im.save(p)
    return p


def render_end_card() -> Path:
    im = Image.new("RGB", (1920, 1080), BG)
    dr = ImageDraw.Draw(im)
    t1 = "Rumahward."
    t2 = "Care for the way home."
    t3 = "One link from a care need to a receipt."
    dr.text(((1920 - dr.textlength(t1, font=f_s(84))) / 2, 270), t1, font=f_s(84), fill=CREAM)
    dr.text(((1920 - dr.textlength(t2, font=f_s(46))) / 2, 382), t2, font=f_s(46), fill=AMBER)
    dr.text(((1920 - dr.textlength(t3, font=f_r(32))) / 2, 448), t3, font=f_r(32), fill=CREAM)
    dr.rectangle((860, 514, 1060, 520), fill=AMBER)

    lines = [
        "live site: rumahward.pages.dev  |  code: github.com/rishi12102005/petfinder-ai-fur-raiser-",
        "notebook: kaggle.com/code/rishirajasekhar/rumahward-model",
        "All pets are fictional. No real money moves. Narration: synthetic voice.",
    ]
    y = 562
    for l in lines:
        dr.text(((1920 - dr.textlength(l, font=f_r(28))) / 2, y), l, font=f_r(28), fill=MUTED)
        y += 56
    p = CARDS / "end_card.png"
    im.save(p)
    return p


async def synth_all():
    AUDIO.mkdir(parents=True, exist_ok=True)
    meta = WORK / "voice_meta.json"
    exp = {"voice": VOICE, "rate": RATE, "pitch": PITCH, "lines": [s[3] for s in SCENES]}
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) == exp:
        if all((AUDIO / f"v_{i:02d}.mp3").exists() for i in range(len(SCENES))):
            print("Reusing cached exact-script narration.")
            return
    for i, sc in enumerate(SCENES):
        mp3 = AUDIO / f"v_{i:02d}.mp3"
        for att in range(4):
            try:
                await edge_tts.Communicate(sc[3], VOICE, rate=RATE, pitch=PITCH).save(str(mp3))
                print(f"  voice {i:02d} [{sc[0]:4s}]: {ffprobe_dur(mp3):.2f}s", flush=True)
                break
            except Exception as exc:
                if att == 3:
                    raise
                print(f"  retry {att+1} for {i:02d}: {exc}", flush=True)
                await asyncio.sleep(1.5 * (att + 1))
    meta.write_text(json.dumps(exp, indent=2), encoding="utf-8")


def write_band_ass(model: WhisperModel, mp3: Path, text: str, label: str, ass_path: Path, dur: float, delay: float = 0.20):
    """Render subtitles + clip label STRICTLY inside the 120px solid bottom band (y=960..1080)."""
    segs, _ = model.transcribe(str(mp3), language="en", word_timestamps=True, vad_filter=False)
    words = [w for s in segs for w in (s.words or [])]
    w_start = words[0].start if words else 0.0
    w_end = words[-1].end if words else ffprobe_dur(mp3)
    span = max(0.4, w_end - w_start)

    s_words = text.split()
    total_chars = max(1, sum(len(x) + 1 for x in s_words))
    chunks, cur, c_len, ch_pos, start_ch = [], [], 0, 0, 0
    for wd in s_words:
        if cur and (c_len + len(wd) + 1 > 104 or (cur[-1].endswith((".", "!", "?")) and c_len > 24)):
            chunks.append((w_start + span * (start_ch / total_chars), w_start + span * (ch_pos / total_chars), " ".join(cur)))
            cur, c_len, start_ch = [], 0, ch_pos
        cur.append(wd)
        c_len += len(wd) + 1
        ch_pos += len(wd) + 1
    if cur:
        chunks.append((w_start + span * (start_ch / total_chars), w_end, " ".join(cur)))

    def fmt(t: float) -> str:
        t = max(0.0, t)
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    # Strictly inside y=960..1080 band! Clip label bottom-left, subtitles centered in band
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Sub,Segoe UI,28,&H00ECF3F6,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,240,240,26,1\n"
        "Style: Lbl,Segoe UI,20,&H0087B9FF,&H000000FF,&H00000000,&H00000000,1,0,0,0,100,100,0.8,0,1,0,0,1,36,24,44,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ev = []
    if label:
        ev.append(f"Dialogue: 1,0:00:00.00,{fmt(dur)},Lbl,,0,0,0,,{label}")
    for st, en, txt in chunks:
        ws = txt.split()
        if len(txt) > 54 and len(ws) > 4:
            mid = len(ws) // 2
            disp = " ".join(ws[:mid]) + r"\N" + " ".join(ws[mid:])
        else:
            disp = txt
        ev.append(f"Dialogue: 0,{fmt(st + delay)},{fmt(en + delay)},Sub,,0,0,0,,{disp}")
    ass_path.write_text(header + "\n".join(ev) + "\n", encoding="utf-8")
    return words


def find_word_time(words, needle: str, fallback: float) -> float:
    n = needle.lower().replace(".", "")
    for w in words:
        t = w.word.lower().replace(",", "").replace(".", "").strip()
        if n in t:
            return max(0.0, float(w.start) + 0.20)
    return fallback


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    CARDS.mkdir(parents=True, exist_ok=True)

    print("Step 1: Synthesizing exact VIDEO_PROMPT.md script ...", flush=True)
    asyncio.run(synth_all())

    print("Step 2: Building 1707x960 + 120px solid band scenes & animated chart ...", flush=True)
    wmodel = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    # Pre-render animated chart steps & end card
    chart_pngs = [render_chart_step(s) for s in range(6)]
    end_png = render_end_card()

    parts = []
    total_dur = 0.0
    for i, (sc_id, kind, label, speech) in enumerate(SCENES):
        mp3 = AUDIO / f"v_{i:02d}.mp3"
        sp_dur = ffprobe_dur(mp3)
        pad_tail = 0.35 if kind != "end" else 1.4
        dur = round(sp_dur + pad_tail + 0.20, 2)
        ass = WORK / f"sub_{i:02d}.ass"
        words = write_band_ass(wmodel, mp3, speech, label, ass, dur)
        ass_esc = str(ass).replace("\\", "/").replace(":", "\\:")
        part = WORK / f"part_{i:02d}.mp4"

        if kind == "end":
            vf = (
                f"scale=1920:1080,fps={FPS},"
                f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0.1, dur-0.4):.2f}:d=0.4,format=yuv420p"
            )
            ffmpeg(
                "-loop", "1", "-framerate", str(FPS), "-i", str(end_png),
                "-i", str(mp3), "-vf", vf,
                "-af", "adelay=200:all=1,loudnorm=I=-16:TP=-1.5:LRA=11,apad",
                "-t", f"{dur:.2f}", "-r", str(FPS),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-ac", "2", str(part),
            )
        elif kind == "chart":
            # Bring in ONE bar at a time as each number is spoken!
            t1 = find_word_time(words, "694", dur * 0.36)
            t2 = find_word_time(words, "674", dur * 0.50)
            t3 = find_word_time(words, "0.5", dur * 0.62)
            t4 = find_word_time(words, "0.01", dur * 0.76)
            t5 = find_word_time(words, "719", dur * 0.88)
            ts = sorted([(t1, 1), (t2, 2), (t3, 3), (t4, 4), (t5, 5)])
            segs_t = [0.0, ts[0][0], ts[1][0], ts[2][0], ts[3][0], ts[4][0], dur]
            c_txt = WORK / "chart_seq.txt"
            lines = []
            for k in range(6):
                sd = max(0.25, segs_t[k + 1] - segs_t[k])
                cp = str(chart_pngs[k].resolve()).replace("\\", "/")
                lines.append(f"file '{cp}'\nduration {sd:.3f}")
            last_cp = str(chart_pngs[5].resolve()).replace("\\", "/")
            lines.append(f"file '{last_cp}'")
            c_txt.write_text("\n".join(lines), encoding="utf-8")
            vf = (
                f"fps={FPS},pad=1920:1080:0:0:color=0x051D1A,"
                f"drawbox=x=0:y=960:w=1920:h=2:color=0x1D5A4F:t=fill,"
                f"subtitles='{ass_esc}',format=yuv420p"
            )
            # Run concat relative to CARDS folder
            ffmpeg(
                "-f", "concat", "-safe", "0", "-i", str(c_txt.resolve()),
                "-i", str(mp3), "-vf", vf,
                "-af", "adelay=200:all=1,loudnorm=I=-16:TP=-1.5:LRA=11,apad",
                "-t", f"{dur:.2f}", "-r", str(FPS),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-ac", "2", str(part),
            )
        else:
            clip_map = {
                "prod": sc_id,
                "prod_c8a": "c8",
                "prod_c8b": "c8",
                "prod_c9a": "c9",
                "prod_c9b": "c9",
            }
            src_clip = CLIPS / f"{clip_map[kind]}.mp4"
            if not src_clip.exists():
                raise FileNotFoundError(f"Missing clip: {src_clip}")
            ss = 0.0
            if kind == "prod_c8b":
                ss = 9.0
            elif kind == "prod_c9b":
                ss = 16.0
            # Exact VIDEO_PROMPT.md layout: 1707x960 centered at TOP (x=106, y=0) + solid 120px bottom band (y=960..1080)
            if kind in ("prod_c9a", "prod_c9b"):
                # Center the 390px-wide emulated phone viewport cleanly (removing the right-side gray void)
                vf = (
                    f"fps={FPS},tpad=stop_mode=clone:stop_duration={dur},"
                    f"crop=496:960:0:0,scale=-2:960:flags=lanczos,"
                    f"pad=1920:1080:(ow-iw)/2:0:color=0x051D1A,"
                    f"drawbox=x=0:y=960:w=1920:h=2:color=0x1D5A4F:t=fill,"
                    f"subtitles='{ass_esc}',format=yuv420p"
                )
            else:
                vf = (
                    f"fps={FPS},tpad=stop_mode=clone:stop_duration={dur},"
                    f"scale=1707:960:flags=lanczos,"
                    f"pad=1920:1080:106:0:color=0x051D1A,"
                    f"drawbox=x=0:y=960:w=1920:h=2:color=0x1D5A4F:t=fill,"
                    f"subtitles='{ass_esc}',format=yuv420p"
                )
            ffmpeg(
                "-ss", f"{ss:.2f}", "-i", str(src_clip),
                "-i", str(mp3), "-vf", vf,
                "-af", "adelay=200:all=1,loudnorm=I=-16:TP=-1.5:LRA=11,apad",
                "-t", f"{dur:.2f}", "-r", str(FPS),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-ac", "2", str(part),
            )

        parts.append(f"file '{part.name}'")
        print(f"  scene {i:02d} [{sc_id:4s}]: {dur:5.2f}s @ {FPS}fps", flush=True)
        total_dur += dur

    print(f"\nTOTAL RUNTIME: {total_dur:.2f}s ({int(total_dur)//60}:{total_dur%60:04.1f}) @ {FPS}fps CFR")
    if total_dur > 178.0:
        print(f"ERROR: exceeds 2:58 (178.0s) cap by {total_dur - 178.0:.2f}s!", file=sys.stderr)
        sys.exit(2)

    concat = WORK / "concat.txt"
    concat.write_text("\n".join(parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", "-movflags", "+faststart", str(OUT_MP4))
    print(f"WROTE: {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes, {ffprobe_dur(OUT_MP4):.2f}s)")


if __name__ == "__main__":
    main()
