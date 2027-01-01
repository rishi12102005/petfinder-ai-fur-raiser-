"""Render the local gallery captures into a narrated, captioned MP4. Requires Windows SAPI and FFmpeg."""
import json
import math
from pathlib import Path
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'data' / 'demo-build'
GALLERY = ROOT / 'submission' / 'media'

# Image, chapter, on-screen message and spoken explanation.
SCENES = [
    ('cover', '', '', 'What can twenty ringgit do for a dog still waiting for a home?'),
    ('start', '00    /    START', 'The start page: one pet, one gift, one button. No real money moves.',
     'The start page shows one pet and one gift. Twenty ringgit feeds Max for about four days.'),
    ('kittens', '00    /    START', 'Or meet Mochi’s kittens. Every pet here is a 3D model drawn by this app.',
     'Or meet three kittens. Each pet is a model drawn by this app.'),
    ('profile', '01    /    RESCUER', 'Meet Max, a fictional senior dog. His picture is a 3D model.',
     'Meet Max, our fictional senior dog. His rescuer needs to budget for food and care.'),
    ('estimate', '01    /    RESCUER', 'About 86% chance of a wait over 30 days. The initial goal is RM 1,415.',
     'The model estimates about an eighty six percent chance of waiting over thirty days. It uses profile details and text. These signals cannot establish medical urgency.'),
    ('cost-edit', '01    /    RESCUER', 'A rescuer can replace each estimate. Vaccination drops from RM 60 to RM 50.',
     'We budget four months of food for this example. Lower the vaccination allowance by ten ringgit.'),
    ('photo', '02    /    PHOTO CHECK', 'Optional PE-Core adds 113 MB. The photo changes the estimate only.',
     'Choosing a photo loads the second model in the browser. It checks framing and visibility, and shows how the photo shifts the estimate. The goal and sponsor order ignore it.'),
    ('campaign', '03    /    DONOR', 'The revised goal is RM 1,405. Links share the plan without the photo or payments.',
     'The revised goal is one thousand four hundred and five ringgit. A link carries the profile and costs. Photos and payments stay in this tab.'),
    ('meet', '03    /    DONOR', 'Donors meet the pet: stroke, shake a paw, walk around.',
     'A donor can meet the pet before giving.'),
    ('pledge', '03    /    DONOR', 'Choose the food milestone and try RM 20 with a sponsor match.',
     'A donor chooses food, leaves matching on, and pledges twenty ringgit. Every payment here is simulated.'),
    ('receipt', '03    /    DONOR', 'RM 20 from the donor + RM 10 from the pool − RM 0.30 in fees = RM 29.70 for care.',
     'The shared pool adds ten. After a thirty sen fee, twenty nine ringgit and seventy sen go to the care plan.'),
    ('guard', '03    /    DONOR', 'RM 2,500 exceeds the cap. The simulated balance stays the same.',
     'A second pledge above the limit is rejected. Real payments would require server controls and verified recipients.'),
    ('share', '03    /    DONOR', 'A signed link shows if it was edited. Also a chat message, pet card and listing add-on.',
     'A signed link that was edited is called out. There is also a pet card and a listing add-on.'),
    ('risk', '04    /    SPONSOR', 'Risk first covers one plan and puts RM 82.50 toward Max.',
     'The sponsor has fifteen hundred ringgit. Ten are already committed. Ranking by long stay risk covers one plan and part of the next.'),
    ('efficiency', '04    /    SPONSOR', 'Risk per ringgit covers three plans. Check who is left out.',
     'Switch to risk per ringgit. Three plans are covered. Expensive cases can fall behind, so a person should review this choice.'),
    ('compare', '05    /    VALIDATION', 'Across 1,825 simulated pools, risk first directed 67.8% to long stays vs 54.8% shuffled.',
     'We keep each rescuer together across grouped folds. A set-aside group was viewed twice, so we do not call it an untouched test. On grouped development replays, risk first directed sixty eight percent of net funds to long stays, versus fifty five percent when shuffled.'),
    ('cost', '06    /    COSTS', '1,000 visitors × 2% × RM 20 gives RM 394 after fees. These are assumptions.',
     'Both models run on the visitor device. Cloudflare Pages static hosting has no asset bandwidth charge on the current tier. If twenty of a thousand visitors give twenty ringgit each, three hundred and ninety four remains after QR processing, before activation, payout and staff costs.'),
    ('zero', '06    /    COSTS', 'At zero conversion the outcome is RM 0. The next test is real donor behavior.',
     'Without donors, that falls to zero. The next test is whether people choose a milestone and follow through.'),
]


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *args], cwd=WORK, check=True)


OWN = WORK / 'own'  # the owner's recordings, voice0.wav onwards; used only when every line has one


def speak(lines):
    """Record each line with the Windows voice, only when the script has changed."""
    record = WORK / 'narration.json'
    if record.exists() and json.loads(record.read_text(encoding='utf-8')) == lines:
        return
    for i, line in enumerate(lines):
        (WORK / 'say.txt').write_text(line, encoding='utf-8')
        subprocess.run(['powershell', '-NoProfile', '-Command',
                        'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                        f"$s.SetOutputToWaveFile((Join-Path (Get-Location) 'voice{i}.wav')); "
                        "$s.Speak([IO.File]::ReadAllText((Join-Path (Get-Location) 'say.txt'))); $s.Dispose()"],
                       cwd=WORK, check=True)
    record.write_text(json.dumps(lines), encoding='utf-8')


def main():
    values = json.loads((WORK / 'demo.json').read_text(encoding='utf-8'))
    assert values['metric-goal'] == 'RM 1,405.00' and values['metric-risk'] == 'about 86% (High)'
    assert '3 of 7' in values['pool-summary'] and '29.70' in values['pledge-receipt']
    own = all((OWN / f'voice{i}.wav').exists() for i in range(len(SCENES)))
    if not own:
        speak([s[3] for s in SCENES])
    voice = 'own/' if own else ''
    script = ['# AI Fur-Raiser walkthrough', '',
              'The video uses local Chrome captures, 3D pets drawn by the app, on-screen summaries and ' + ('a recorded voice' if own else 'an offline synthetic voice') + '. No donations occur.', '']
    parts = []
    total = 0
    for i, (image, chapter, line, speech) in enumerate(SCENES):
        with wave.open(str(WORK / f'{voice}voice{i}.wav'), 'rb') as w:
            duration = math.ceil((w.getnframes() / w.getframerate() + 0.55) * 10) / 10
        script.extend([f'## {int(total)//60}:{int(total)%60:02d} · {image.replace("-", " ").title()}', '', speech, ''])
        total += duration
        filters = ['scale=1600:900:flags=lanczos']
        if i:
            for label, content in [('chapter', chapter + '     •     LOCAL DEMO'), ('line', line)]:
                (WORK / f'{label}.txt').write_text(content, encoding='utf8')
            filters += ['pad=1920:1080:160:0:color=0x093D36',
                        'drawbox=x=160:y=918:w=80:h=6:color=0xFFB987:t=fill',
                        "drawtext=fontfile='C\\:/Windows/Fonts/segoeuib.ttf':textfile=chapter.txt:fontsize=26:fontcolor=0xFFCA9F:x=160:y=943:expansion=none",
                        "drawtext=fontfile='C\\:/Windows/Fonts/segoeui.ttf':textfile=line.txt:fontsize=38:fontcolor=white:x=160:y=992:expansion=none"]
        else:
            filters = ['scale=1920:1080:flags=lanczos']
        filters += ['format=yuv420p', f'fade=t=out:st={duration-.14}:d=0.14']
        part = f'clip{i:02d}.mp4'
        frames = WORK / f'{image}.frames' / 'list.txt'
        if i and frames.exists():
            # Live frames, then the last one held while the line finishes.
            source = ['-f', 'concat', '-safe', '0', '-i', str(frames)]
            filters = ['fps=20', f'tpad=stop_mode=clone:stop_duration={duration}'] + filters
        else:
            source = ['-loop', '1', '-framerate', '20', '-i', str((GALLERY if not i else WORK) / f'{image}.png')]
        ffmpeg(*source, '-i',f'{voice}voice{i}.wav','-vf',','.join(filters),'-af','adelay=260:all=1,apad','-t',str(duration),
               '-filter_threads','2','-c:v','libx264','-threads','3','-preset','veryfast','-crf','16','-c:a','aac','-ar','48000','-b:a','128k',part)
        parts.append(f"file '{part}'")
        print(image, duration, flush=True)
    assert total < 178
    (WORK / 'clips.txt').write_text('\n'.join(parts),encoding='utf-8')
    ffmpeg('-f','concat','-safe','0','-i','clips.txt','-c','copy','-movflags','+faststart',str(GALLERY / 'walkthrough.mp4'))
    (GALLERY.parent / 'DEMO_SCRIPT.md').write_text('\n'.join(script),encoding='utf-8')
    print('Approximate runtime in seconds',round(total,2))


if __name__ == '__main__':
    main()
