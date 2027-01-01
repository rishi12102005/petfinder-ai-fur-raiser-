"""Read-only local archive and extracted input audit. Never outputs dataset rows."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import zipfile

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / 'data'


def sha(path):
    with path.open('rb') as f:
        import hashlib
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    archive = DATA / 'petfinder-ai-fur-good.zip'
    folders, shapes, content = Counter(), {}, Counter()
    if not archive.exists():
        # The original ZIP is intentionally removed after extraction. Audit the
        # extracted inputs without pretending to compare them with that archive.
        paths = [p for folder in ('petfinder-adoption-prediction', 'petfinder-pawpularity-score')
                 for p in (DATA / folder).rglob('*') if p.is_file()]
        def inspect_path(path):
            raw = path.read_bytes()
            if path.suffix == '.json':
                json.loads(raw)
            elif path.suffix == '.jpg':
                with Image.open(BytesIO(raw)) as image:
                    if image.format != 'JPEG':
                        raise ValueError('Unexpected format: ' + str(path))
                    image.load()
            elif path.suffix == '.csv':
                rows = csv.reader(StringIO(raw.decode('utf-8-sig'), newline=''))
                width = len(next(rows))
                count = 0
                for row in rows:
                    if len(row) != width:
                        raise ValueError('Inconsistent CSV width: ' + str(path))
                    count += 1
                return str(path.parent.relative_to(DATA)), path.suffix, sha256(raw).digest(), (count, width), str(path.relative_to(DATA))
            return str(path.parent.relative_to(DATA)), path.suffix, sha256(raw).digest(), None, None
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, (parent, suffix, digest, shape, name) in enumerate(pool.map(inspect_path, paths, buffersize=24), 1):
                folders[parent] += 1
                content[(suffix, digest)] += 1
                if shape is not None:
                    shapes[name] = shape
                if i % 25000 == 0:
                    print(i, 'extracted files checked', flush=True)
        print('Extracted files checked', len(paths))
        print('Files per directory', json.dumps(folders, sort_keys=True, indent=2))
        print('CSV shapes', json.dumps(shapes, sort_keys=True))
        for suffix in ('.csv', '.json', '.jpg'):
            hist = [n for (ext, _), n in content.items() if ext == suffix]
            print(suffix, sum(hist), 'files,', len(hist), 'unique byte strings')
        return
    print('Archive SHA256', sha(archive), flush=True)
    with zipfile.ZipFile(archive) as z:
        entries = [x for x in z.infolist() if not x.is_dir()]
        names = {e.filename for e in entries}
        assert len(entries) == len(names), 'Repeated archive names'
        found = {p.relative_to(DATA).as_posix() for folder in
                 ('petfinder-adoption-prediction', 'petfinder-pawpularity-score')
                 for p in (DATA / folder).rglob('*') if p.is_file()}
        if names != found:
            raise ValueError(f'{len(names-found)} missing, {len(found-names)} unexpected files')
        def inspect(entry):
            path = DATA / entry.filename
            raw = z.read(entry)  # ZipFile also checks the entry CRC
            if path.read_bytes() != raw:
                raise ValueError('Archive mismatch on ' + path.name)
            if path.suffix == '.json':
                json.loads(raw)
            elif path.suffix == '.jpg':
                with Image.open(BytesIO(raw)) as image:
                    if image.format != 'JPEG':
                        raise ValueError('Unexpected format')
                    image.load()
            elif path.suffix == '.csv':
                rows = csv.reader(StringIO(raw.decode('utf-8-sig'), newline=''))
                width = len(next(rows))
                count = 0
                for row in rows:
                    if len(row) != width:
                        raise ValueError('Inconsistent CSV width in ' + path.name)
                    count += 1
                shapes[entry.filename] = (count, width)
            return str(path.parent.relative_to(DATA)), path.suffix, sha256(raw).digest()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, (parent, suffix, digest) in enumerate(pool.map(inspect, entries, buffersize=24), 1):
                folders[parent] += 1
                content[(suffix, digest)] += 1
                if i % 25000 == 0:
                    print(i, 'entries checked', flush=True)
    print('Exact matches', len(names))
    print('Files per directory', json.dumps(folders, sort_keys=True, indent=2))
    print('CSV shapes', json.dumps(shapes, sort_keys=True))
    for suffix in ('.csv', '.json', '.jpg'):
        hist = [n for (ext, _), n in content.items() if ext == suffix]
        print(suffix, sum(hist), 'files,', len(hist), 'unique byte strings')


if __name__ == '__main__':
    main()
