"""Serve only this run's dashboard and task artifacts on loopback; no request logs."""
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote,unquote,urlsplit
import errno
import fcntl
import json
import os

ROOT=Path(__file__).resolve().parent
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT),**kwargs)
    def log_message(self,*args):pass
    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        super().end_headers()
    def list_directory(self,path):
        self.send_error(404)
        return None
    def send_head(self):
        relative=unquote(urlsplit(self.path).path).lstrip('/') or 'progress.html'
        parts=Path(relative).parts
        target=(ROOT/relative).resolve()
        if any(p.startswith('.') for p in parts) or not target.is_relative_to(ROOT) or target.suffix not in {'.html','.png','.json','.csv','.gz','.ipynb','.pt','.log'}:
            self.send_error(404)
            return None
        self.path=quote('/'+relative,safe='/')
        return super().send_head()

if __name__=='__main__':
    with (ROOT/'.server.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Dashboard server already running.')
        server=None
        for port in range(8765,8776):
            try:
                server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
                break
            except OSError as error:
                if error.errno!=errno.EADDRINUSE:raise
        if server is None:raise RuntimeError('No dashboard port available in the configured range.')
        data=json.dumps(dict(url=f'http://127.0.0.1:{port}/',scope='loopback; only this production run directory'),indent=2)+'\n'
        temporary=ROOT/'host.json.tmp';temporary.write_text(data);os.replace(temporary,ROOT/'host.json')
        print(f'Dashboard available at http://127.0.0.1:{port}/',flush=True)
        server.serve_forever()
