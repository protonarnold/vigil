"""A tiny local browser demo for Vigil. Binds only to 127.0.0.1."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from inference import classify


MAX_UPLOAD_BYTES = 12 * 1024 * 1024

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vigil — camera demo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f2ef;color:#171a18;font:16px/1.5 system-ui,Segoe UI,sans-serif}.wrap{max-width:980px;margin:0 auto;padding:26px 18px 44px}.top{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #cbd0c8;padding-bottom:14px}.brand{font-weight:850;letter-spacing:.14em;font-size:22px}.tag{font-size:12px;color:#59615a;letter-spacing:.12em}.hero{padding:30px 0 18px}.eyebrow{font-size:12px;font-weight:750;letter-spacing:.14em;color:#617160}h1{font-size:clamp(28px,5vw,48px);line-height:1.08;margin:7px 0 12px;max-width:720px}.lead{max-width:680px;color:#4d554f;margin:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:18px}.card{background:#fff;border:1px solid #d2d7d0;border-radius:12px;padding:20px;box-shadow:0 5px 20px #1820100a}.card h2{font-size:17px;margin:0 0 10px}.drop{border:1px dashed #a7b0a5;border-radius:10px;padding:16px;background:#fafbf9}.drop input{max-width:100%;font:inherit}.preview{display:none;margin-top:14px;width:100%;max-height:310px;object-fit:contain;background:#f0f1ef;border-radius:8px}.go{border:0;border-radius:8px;background:#18211b;color:white;font:700 15px system-ui;padding:11px 16px;margin-top:14px;cursor:pointer}.go:disabled{opacity:.45;cursor:wait}.result{min-height:190px;display:grid;align-content:center}.empty{color:#717a72}.label{font-size:28px;font-weight:850}.action{display:inline-block;margin-top:10px;padding:5px 10px;border-radius:999px;background:#e5eee5;font-size:13px;font-weight:800}.action.record{background:#fff0cc;color:#563d00}.confidence{color:#59615a;margin-top:6px}.notice{margin-top:16px;padding:13px 15px;background:#fff7e5;border-left:4px solid #d49b20;border-radius:5px;color:#503c12;font-size:13px}.footer{margin-top:20px;color:#656e66;font-size:12px}@media(max-width:700px){.grid{grid-template-columns:1fr}.tag{max-width:130px;text-align:right}}
</style></head><body><main class="wrap">
<header class="top"><div class="brand">VIGIL</div><div class="tag">SMALL CPU MODEL · ONE IMAGE AT A TIME</div></header>
<section class="hero"><div class="eyebrow">FARM CAMERA TRIAGE</div><h1>Should this animal photo be saved?</h1><p class="lead">Choose one picture. Vigil checks it on this computer and shows a familiar class or “unfamiliar”, plus its RECORD / SKIP decision.</p></section>
<section class="grid"><div class="card"><h2>1 · Choose a photo</h2><div class="drop"><input id="photo" type="file" accept="image/*"><img id="preview" class="preview" alt="Selected animal preview"></div><button class="go" id="run" disabled>Run one-image check</button></div>
<div class="card"><h2>2 · Model decision</h2><div class="result" id="result"><div class="empty">The result will appear here.</div></div></div></section>
<aside class="notice"><b>Prototype limitation:</b> on its held-out butterfly/spider test, this model missed 88.56% of unfamiliar images. This demo shows the model as measured; it is not ready to monitor a farm unattended.</aside>
<div class="footer">The image is sent only to the local demo server at 127.0.0.1. It is not uploaded to GitHub or another service.</div>
</main><script>
const input=document.querySelector('#photo'),preview=document.querySelector('#preview'),button=document.querySelector('#run'),result=document.querySelector('#result');
input.addEventListener('change',()=>{const f=input.files[0];button.disabled=!f;if(!f)return;preview.src=URL.createObjectURL(f);preview.style.display='block';result.innerHTML='<div class="empty">Ready. Run one-image check.</div>';});
button.addEventListener('click',async()=>{const file=input.files[0];if(!file)return;if(file.size>12*1024*1024){result.textContent='Choose an image smaller than 12 MiB.';return;}button.disabled=true;button.textContent='Checking…';result.innerHTML='<div class="empty">Running on CPU…</div>';try{const r=await fetch('/classify',{method:'POST',headers:{'Content-Type':file.type||'application/octet-stream'},body:file});const data=await r.json();if(!r.ok)throw new Error(data.error||'Could not read that image.');const cls=document.createElement('div');cls.className='label';cls.textContent=data.class;const action=document.createElement('div');action.className='action '+(data.action==='RECORD'?'record':'');action.textContent=data.action;const conf=document.createElement('div');conf.className='confidence';conf.textContent='Confidence: '+(data.confidence*100).toFixed(1)+'%';result.replaceChildren(cls,action,conf);}catch(e){result.textContent=e.message;}finally{button.disabled=false;button.textContent='Run one-image check';}});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        payload = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/classify":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                self.reply(400, {"error": "Choose an image smaller than 12 MiB."})
                return
            if size > MAX_UPLOAD_BYTES:
                # Drain the request before replying so the client can receive
                # the 413 response without its still-uploading body resetting
                # the connection.
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self.reply(413, {"error": "Choose an image smaller than 12 MiB."})
                return
            raw = self.rfile.read(size)
            if len(raw) != size:
                self.reply(400, {"error": "The image upload was incomplete."})
                return
            with Image.open(BytesIO(raw)) as image:
                image.load()
                label, confidence, action = classify(image)
            self.reply(200, {"class": label, "confidence": confidence, "action": action})
        except (UnidentifiedImageError, OSError, ValueError) as error:
            self.reply(400, {"error": f"Could not read image: {error}"})
        except Exception as error:
            self.reply(500, {"error": f"Inference failed: {error}"})

    def reply(self, code, data):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        print("[demo] " + format % args)


def main():
    parser = argparse.ArgumentParser(description="Run the Vigil animal triage demo on this computer.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Vigil demo ready at http://127.0.0.1:{args.port}/")
    print("Press Ctrl+C to stop it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVigil demo stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
