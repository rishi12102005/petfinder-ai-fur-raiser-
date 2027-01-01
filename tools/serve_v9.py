"""Local-only app with optional V9 rescoring. Run python tools/serve_v9.py."""
import argparse
import base64
import io
import json
import math
import os
import threading
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
APP = Path(__file__).resolve().parents[1] / 'app'
BUSY = threading.Lock()
MAX_BODY = 17 * 1024 * 1024


@lru_cache(maxsize=2)
def model(with_image):
    from v9 import OUT
    import joblib
    return joblib.load(OUT / ('adoption.joblib' if with_image else 'routes/profile.joblib'))


def score(data):
    import numpy as np
    import pandas as pd
    from PIL import Image
    from threadpoolctl import threadpool_limits
    from v9 import FIELDS, inputs, predict
    from v9_routes import profile_inputs
    from v9_predict import encode
    profile = data['profile']
    row = {key: float(profile[key]) for key in FIELDS if key != 'PhotoAmt'}
    if not all(math.isfinite(v) and 0 <= v <= 1e7 for v in row.values()):
        raise ValueError('Invalid numeric field')
    if row['Type'] not in (1, 2) or row['Quantity'] < 1:
        raise ValueError('Invalid listing')
    for key, limit in [('Name', 256), ('Description', 10000)]:
        value = profile.get(key, '')
        if not isinstance(value, str) or len(value) > limit:
            raise ValueError('Invalid text')
        row[key] = value
    photos = []
    gallery = data.get('photos', [data['photo']] if data.get('photo') else [])
    if not isinstance(gallery,list) or len(gallery)>30:
        raise ValueError('Invalid photo list')
    for encoded in gallery:
        stream = io.BytesIO(base64.b64decode(encoded, validate=True))
        with Image.open(stream) as im:
            if (im.format not in ('JPEG','PNG','WEBP') or im.width * im.height > 24000000
                    or max(im.size) > 32 * min(im.size)):
                raise ValueError('Unsupported image')
            im.verify()
        stream.seek(0)
        photos.append(stream)
    # The actual gallery count is available as metadata even without pixel access.
    count = float(profile.get('PhotoAmt',0))
    if not count.is_integer() or not 0 <= count <= 10000:
        raise ValueError('Invalid photo count')
    row['PhotoAmt'] = len(photos) if photos else int(count)
    with threadpool_limits(limits=3):
        emb = encode(row['Description'], photos)
        if photos:
            x, text = inputs(pd.DataFrame([row]), emb)
        else:
            x, text, emb = profile_inputs(pd.DataFrame([row]),emb['text'])
        p, mass = predict(model(bool(photos)), x, text, emb, np.array([0]))
    if not 0 <= p[0] <= 1 or not np.isclose(mass.sum(), 1):
        raise RuntimeError('Invalid model output')
    route = 'gallery' if len(photos)>1 else 'first' if photos else 'profile'
    return dict(model='v9', route=route,
                probability=float(p[0]), photos=len(photos))


class Handler(SimpleHTTPRequestHandler):
    def local(self):
        return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        super().end_headers()

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        if urlsplit(self.path).path not in ('/', '/index.html'):
            return super().do_GET()
        page = (APP/'index.html').read_text('utf8').replace(
            '<html lang="en">', '<html lang="en" data-local-v9="true">', 1)
        body = page.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != '/api/v9' or not self.local() or self.headers.get('Origin') != 'http://' + self.headers['Host']:
            return self.send_error(403)
        if self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        try:
            length = int(self.headers.get('Content-Length','0'))
        except ValueError:
            return self.send_error(400)
        if not 0 < length <= MAX_BODY:
            return self.send_error(413)
        if not BUSY.acquire(blocking=False):
            return self.send_error(503)
        try:
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            body = json.dumps(score(data), allow_nan=False).encode()
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.send_error(400)
        except Exception as exc:
            self.log_error('V9 error: %s', type(exc).__name__)
            return self.send_error(503)
        finally:
            BUSY.release()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--port',type=int,default=8769)
    args = cli.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port), partial(Handler,directory=str(APP))) as server:
        print(f'http://127.0.0.1:{server.server_port}',flush=True)
        server.serve_forever()
