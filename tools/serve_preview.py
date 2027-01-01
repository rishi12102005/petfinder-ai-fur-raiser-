"""Local preview static server with Cache-Control: no-store so JS modules never go stale.

Usage: python tools/serve_preview.py --port 8081 --directory data/review/nextgen_preview
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class NoCacheHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bind', default='127.0.0.1')
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--directory', required=True)
    args = ap.parse_args()
    handler = partial(NoCacheHandler, directory=args.directory)
    with ThreadingHTTPServer((args.bind, args.port), handler) as srv:
        print(f'Serving {args.directory} on http://{args.bind}:{args.port}/ (no-store)', flush=True)
        srv.serve_forever()


if __name__ == '__main__':
    main()
