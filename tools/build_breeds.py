"""Build app/src/breeds.js from the researched breed rows in docs/breed_research/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs' / 'breed_research'
# Numbers are stored as percentages, in this order; breedSpec() reads them back.
NUMBERS = {
    1: ['leg', 'body', 'girth', 'chest', 'tuck', 'neck', 'size', 'head', 'skull', 'muzzle', 'muzzleW', 'earSize'],
    2: ['leg', 'body', 'girth', 'size', 'neck', 'skull', 'muzzle', 'cheek', 'earSize'],
}
# Their standards allow essentially one coat colour, so it wins over the form's colour.
ONE_COLOUR = {'West Highland White Terrier Westie', 'Samoyed', 'Maltese', 'Kuvasz', 'Akbash', 'Weimaraner', 'Irish Setter',
              'Bombay', 'Russian Blue', 'Chartreux', 'Korat', 'Havana', 'Nebelung'}
WORDS = {1: ['ear', 'tail', 'coat', 'pattern'], 2: ['head', 'ear', 'tail', 'coat', 'pattern']}


def flags(row):
    out = 'w' * int(row.get('wrinkle') or 0)
    out += ''.join(letter for letter, key in (('b', 'beard'), ('k', 'topknot'), ('r', 'ruff'), ('f', 'feather')) if row.get(key))
    return out + ('t' if int(row.get('toes') or 5) > 5 else '')


def line(row, kind):
    numbers = ','.join(str(round(float(row[key]) * (1 if key == 'size' else 100))) for key in NUMBERS[kind])
    name = row['name']
    assert '|' not in name and '`' not in name and '\n' not in name, name
    words = [str(row[key]) for key in WORDS[kind]]
    colours = [row[key].lstrip('#').lower() for key in ('eye', 'nose')]
    assert all(len(c) == 6 and int(c, 16) >= 0 for c in colours), name
    coat = row['colors'][0].lstrip('#').lower() if name in ONE_COLOUR else ''
    return '|'.join([str(int(row['id'])), name, numbers, *words, flags(row), *colours, coat])


def main():
    blocks = {}
    for kind, names in ((1, ['dogs_a', 'dogs_b']), (2, ['cats'])):
        rows = [r for n in names for r in json.loads((SOURCE / f'{n}.json').read_text(encoding='utf-8'))]
        assert len({r['id'] for r in rows}) == len(rows)
        blocks[kind] = '\n'.join(line(r, kind) for r in sorted(rows, key=lambda r: r['name']))
        print(kind, len(rows))
    text = (ROOT / 'tools' / 'breeds_reader.js').read_text(encoding='utf-8')
    text = text.replace('__DOGS__', blocks[1]).replace('__CATS__', blocks[2])
    (ROOT / 'app' / 'src' / 'breeds.js').write_text(text, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
