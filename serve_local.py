# Local test server (adds the .mjs/.wasm types and the headers for multi-threading).
# Usage: python serve_local.py . 8000   then open http://127.0.0.1:8000
import http.server, sys, mimetypes
mimetypes.add_type('application/javascript','.mjs'); mimetypes.add_type('application/wasm','.wasm')
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy','same-origin'); self.send_header('Cross-Origin-Embedder-Policy','require-corp'); super().end_headers()
    def log_message(self,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',int(sys.argv[2])),lambda *a,**k:H(*a,directory=sys.argv[1],**k)).serve_forever()
