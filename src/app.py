"""CIFAKE local demo. Place in src alongside evaluate_cnn.py.

    python src/app.py
    python src/app.py "path/to/image.jpg"
"""
import base64
import io
import json
import sys
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from threading import Lock
from urllib.parse import urlsplit, parse_qs

import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from evaluate_cnn import load_model, predict
from fft_features import extract_fft_features, log_magnitude_spectrum
from preprocessing import (PROJECT_ROOT, PROCESSED_DIR, gaussian_blur,
                           jpeg_compress, laplacian, load_split)

LIMIT = 12 * 1024 * 1024
LABELS = ["REAL", "FAKE"]


def read_image(raw):
    """Apply EXIF orientation and convert uploads to the 32x32 RGB model input."""
    if len(raw) > LIMIT:
        raise ValueError("The image must be 12 MB or smaller.")
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
        if image.width * image.height > 25000000:
            raise ValueError("Please choose an image of 25 megapixels or less.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.array(image.resize((32, 32), Image.Resampling.LANCZOS))


def apply_condition(image, condition):
    # Start from the unmodified input each time, as in prepare_data.py.
    if condition == "original":
        return image
    if condition in ("jpeg75", "jpeg50"):
        return jpeg_compress(image, 75 if condition == "jpeg75" else 50)
    if condition in ("blur05", "blur15"):
        return gaussian_blur(image, 0.5 if condition == "blur05" else 1.5)
    raise ValueError("Invalid test condition.")


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def display_map(values):
    # Scaling is only for display. Predictions use the original feature values.
    values = values - values.min()
    return png((255 * values / max(float(values.max()), 1e-8)).astype(np.uint8))


class Classifier:
    def __init__(self):
        self.rgb = load_model("rgb")
        self.lap = load_model("laplacian")
        # Load only the trusted project artifact produced by train_svm.py.
        self.svm = joblib.load(PROJECT_ROOT / "models" / "fft_svm.joblib")["model"]
        if list(self.svm.classes_) != [0, 1]:
            raise ValueError("Expected SVM labels 0 = REAL and 1 = FAKE.")

    def analyze(self, image):
        batch = image[None]
        rgb = float(predict(self.rgb, batch, "rgb")[0])
        lap = float(predict(self.lap, batch, "laplacian")[0])
        features = extract_fft_features(batch)
        margin = float(self.svm.decision_function(features)[0])
        if not np.isfinite([rgb, lap, margin]).all():
            raise ValueError("The model did not produce a valid score.")
        return {
            "labels": [LABELS[int(rgb >= .5)], LABELS[int(lap >= .5)],
                       LABELS[int(self.svm.predict(features)[0])]],
            "scores": [rgb, lap, margin],
            "views": [png(image), display_map(np.abs(laplacian(image)).mean(axis=2)),
                      display_map(log_magnitude_spectrum(batch)[0])]
        }


class LocalDemo(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    request_lock = Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data, mime="application/json"):
        raw = (data if mime == "text/html" else json.dumps(data)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; img-src data:; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.headers.get("Host") != self.server.address or self.path != "/":
            return self.reply(404, {})
        self.reply(200, PAGE.replace("__COUNT__", str(self.server.count)), "text/html")

    def do_POST(self):
        route = urlsplit(self.path)
        if (self.headers.get("Host") != self.server.address or
                self.headers.get("Origin") != "http://" + self.server.address or
                route.path != "/analyze"):
            return self.reply(403, {"error": "Please reopen the local app."})
        try:
            params = parse_qs(route.query)
            index = int(params.get("sample", ["-1"])[0])
            truth = None
            if index == -1:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= LIMIT:
                    raise ValueError("Please choose an image of 12 MB or less.")
                image = read_image(self.rfile.read(size))
            else:
                if not 0 <= index < self.server.count:
                    raise ValueError("This sample does not exist.")
                image = self.server.images[index]
                truth = LABELS[int(self.server.labels[index])]
            image = apply_condition(image, params.get("condition", ["original"])[0])
            with self.server.request_lock:
                result = self.server.classifier.analyze(image)
            result["truth"] = truth
            self.reply(200, result)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            self.reply(400, {"error": "The file could not be read. Try JPG, PNG or WebP."})
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            self.reply(500, {"error": "The analysis failed. Check the terminal output."})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CIFAKE · Image analysis</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142436;--muted:#546579;--edge:#dbe2e9;--brand:#254ed4;--real:#00715c;--fake:#b44119}
body{background:#f4f6f9;color:var(--ink);margin:0;font:15px/1.5 'Segoe UI',Arial,sans-serif}
main,header>div{width:min(1100px,93%);margin:auto}
header{border-bottom:1px solid var(--edge);background:white}
header>div,.row,.title,.badge,.tabs,.top{display:flex;align-items:center;gap:12px}
header>div{height:65px}.space{flex:1}header b{font-size:21px;letter-spacing:-.7px}
header span,.small,footer{font-size:13px;color:var(--muted)}
.badge{gap:7px;font-size:13px}.dot{width:8px;height:8px;border-radius:100%;background:#009674}
.top{justify-content:space-between;flex-wrap:wrap;margin:28px 0 20px}
h1,h2,p{margin:0}h1{font-size:clamp(27px,3vw,35px);line-height:1.2;letter-spacing:-1.2px}
p{color:var(--muted);margin-top:6px}
button{font:600 14px 'Segoe UI',Arial;color:var(--ink);background:white;border:1px solid var(--edge);
padding:10px 14px;border-radius:9px;cursor:pointer;display:inline-flex;align-items:center;gap:8px}
button:hover{background:#eef3ff;border-color:#b6c6de}button:focus-visible{outline:3px solid #86b7ff}
.primary{background:var(--brand);color:white;border:0;padding:14px 21px}
.primary:hover{background:#173aa7}.panel,article{background:#fff;border-radius:15px;border:1px solid var(--edge)}
.panel{padding:14px 19px}.row{flex-wrap:wrap}.title{flex:1;min-width:145px}
#name{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.nav{font-size:20px;padding:6px 13px}#reveal{color:var(--brand)}
.tabs{flex-wrap:wrap;gap:6px;margin:16px 0}.tabs button{font-size:13px;background:transparent;border-color:transparent}
.tabs button:hover{background:#e3e9f6}.tabs button.active{color:white;background:#203752}
.tabs b{font-size:13px;margin-right:7px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
article{padding:19px;box-shadow:0 3px 8px #26374504}
h2{font-size:19px;letter-spacing:-.4px}.number{font:600 12px monospace;color:var(--muted)}
.view{margin:15px 0;display:grid;place-items:center;border-radius:10px;overflow:hidden;
background:#102032;background-image:radial-gradient(#304359 0.8px,transparent 0.8px);background-size:9px 9px}
.view img{display:block;width:min(100%,clamp(160px,25vh,245px));image-rendering:pixelated;aspect-ratio:1}
.result{display:flex;justify-content:space-between;align-items:center;margin-top:14px}
.tag{padding:5px 11px;font-size:14px;letter-spacing:.4px;border-radius:7px;font-weight:700}
.real{color:var(--real);background:#def6ec}.fake{color:var(--fake);background:#fff0e6}
.score{font-size:24px;font-weight:650;letter-spacing:-.7px;font-variant-numeric:tabular-nums}
.note{border-top:1px solid var(--edge);padding-top:12px;margin-top:18px;font-size:13px;color:var(--muted)}
footer{margin:20px 0 30px;max-width:960px}#msg:empty{display:none}
#msg{margin:15px 0;padding:12px;background:#e2ebff;border-radius:9px}
#msg.error{background:#ffe0d6;color:#742910}
[hidden]{display:none!important}body.drag main{outline:3px dashed var(--brand);outline-offset:10px}
@media(max-width:790px){.grid{grid-template-columns:1fr}.row{gap:7px}.panel{padding:12px}
.title{flex-basis:100%}.tabs b{flex-basis:100%}.tabs button{padding:8px}.top{margin-top:18px}
header span{display:none}button{padding:9px}.grid:empty{display:none}}
</style></head>
<body>
<header><div>
<svg width="30" height="30" viewBox="0 0 30 30" fill="#254ed4" aria-hidden="true">
<path d="M0 0h13v13H0zM0 17h13v13H0zM17 17h13v13H17zM17 0h5v5h-5zM25 8h5v5h-5zM17 8h5v5h-5z"/></svg>
<b>CIFAKE</b><span>SENG 435</span><div class="space"></div><div class="badge"><i class="dot"></i>Local analysis</div>
</div></header>
<main>
<div class="top"><div><h1>Image analysis</h1>
<p>Choose a test sample or drag and drop your own image.</p></div>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp" hidden>
<button class="primary" id="upload"><svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M10 14V2M5 7l5-5 5 5M2 12v5h16v-5"/></svg>Upload image</button></div>
<section class="panel row">
<div class="title"><strong id="name">Choose an image</strong></div>
<button id="reveal" hidden>Show label</button>
<button id="samples" hidden>Back to test set</button>
<button id="prev" class="nav" aria-label="Previous sample">←</button>
<button id="next" class="nav" aria-label="Next sample">→</button>
</section>
<div class="tabs" id="tabs"><b>Test condition</b></div>
<div id="msg" role="status"></div>
<section class="grid" id="cards" aria-live="polite"></section>
<footer>REAL means a real photo and FAKE means an AI-generated image. CNN percentages are the model score of the predicted class.
A positive SVM score means FAKE and a negative score means REAL. The models were trained on 32 × 32 pixel CIFAKE images.
Predictions can be misleading for images from other sources. Images are processed on this computer.</footer>
</main>
<script>
const el=id=>document.getElementById(id), count=__COUNT__;
let index=0, file=null, condition='original', truth=null, revealed=false, serial=0;
const conditions={original:'Original',jpeg75:'JPEG 75',jpeg50:'JPEG 50',blur05:'Blur σ = 0.5',blur15:'Blur σ = 1.5'};
const titles=['CNN-RGB','CNN-Laplacian','FFT + Linear SVM'];
const hints=['RGB input · 32 × 32','Laplacian magnitude · 3 × 3 filter','FFT spectrum · 24 radial features'];
for(const [key,label] of Object.entries(conditions)){
  const b=document.createElement('button'); b.textContent=label; b.dataset.key=key;
  b.onclick=()=>{condition=key; analyze()}; el('tabs').append(b);
}
function showTruth(){
  el('reveal').hidden=!truth;
  el('reveal').textContent=revealed?'True label · '+truth:'Show label';
}
el('reveal').onclick=()=>{revealed=!revealed;showTruth()};
function showCards(r){
  el('cards').innerHTML=titles.map((title,i)=>{
    const real=r.labels[i]==='REAL', v=r.scores[i];
    const value=i===2?((v>0?'+':'')+v.toFixed(3)):((real?1-v:v)*100).toFixed(2)+'%';
    return '<article><div class="row"><h2>'+title+'</h2><div class="space"></div><span class="number">0'+(i+1)+'</span></div>'+
      '<div class="view"><img alt="'+hints[i]+'" src="'+r.views[i]+'"></div><div class="small">'+hints[i]+'</div>'+
      '<div class="result"><span class="tag '+(real?'real':'fake')+'">'+r.labels[i]+'</span><span class="score">'+value+'</span></div>'+
      '<div class="note">'+(i===2?'SVM decision score':'Score of the predicted class')+'</div></article>';
  }).join('');
}
async function analyze(){
  const id=++serial;
  el('cards').replaceChildren();
  el('samples').hidden=!file||!count;
  el('next').hidden=el('prev').hidden=!!file||!count;
  el('name').textContent=file?file.name:count?'Test sample '+(index+1)+' / '+count:'JPG, PNG or WebP · Up to 12 MB';
  truth=null;showTruth();
  for(const b of el('tabs').querySelectorAll('button')){
    const active=b.dataset.key===condition;b.classList.toggle('active',active);b.setAttribute('aria-pressed',active);
  }
  if(!file&&!count)return;
  el('msg').textContent='Processing image…';el('msg').className='';
  try{
    if(file&&file.size>12*1024*1024)throw Error('Please choose an image of 12 MB or less.');
    const res=await fetch('/analyze?sample='+(file?-1:index)+'&condition='+condition,{method:'POST',body:file});
    const r=await res.json(); if(serial!==id)return;
    if(!res.ok)throw Error(r.error);
    showCards(r);truth=r.truth;showTruth();el('msg').textContent='';
  }catch(err){if(serial===id){el('msg').className='error';el('msg').textContent=err.message}}
}
function sample(delta){file=null;index=(index+delta+count)%count;revealed=false;analyze()}
function selectFile(f){if(f){file=f;condition='original';revealed=false;analyze()}}
el('prev').onclick=()=>sample(-1);el('next').onclick=()=>sample(1);
el('samples').onclick=()=>{condition='original';sample(0)};
el('upload').onclick=()=>el('file').click();
el('file').onchange=e=>{selectFile(e.target.files[0]);e.target.value=''};
document.ondragover=e=>{e.preventDefault();document.body.classList.add('drag')};
document.ondragleave=()=>document.body.classList.remove('drag');
document.ondrop=e=>{e.preventDefault();document.body.classList.remove('drag');selectFile(e.dataTransfer.files[0])};
analyze();
</script></body></html>"""


def main():
    print("Loading CNN-RGB, CNN-Laplacian and FFT + SVM ...", flush=True)
    classifier = Classifier()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as file:
            result = classifier.analyze(read_image(file.read(LIMIT + 1)))
        for i, name in enumerate(["CNN-RGB", "CNN-Laplacian", "FFT+LinearSVM"]):
            metric = "SVM margin" if i == 2 else "FAKE score"
            print(f"{name}: {result['labels'][i]} | {metric} = {result['scores'][i]:.5f}")
        return

    with LocalDemo(("127.0.0.1", 0), Handler) as server:
        server.classifier = classifier
        server.count = 0
        if (PROCESSED_DIR / "test.npz").exists():
            server.images, server.labels = load_split("test")
            server.count = len(server.labels)
        server.address = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.address + "/"
        print(f"Open {url}  |  Stop: Ctrl+C", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")


if __name__ == "__main__":
    main()
