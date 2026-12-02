"""Serve the demo and sample one image when the page asks.

    python demo/serve.py

Then open http://127.0.0.1:8000/demo/index.html
The live sample is written under demo/data/live/. It does not touch results/step6.
"""

import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dataset"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import image_metrics  # noqa: E402
from sampling import draw, save_png  # noqa: E402

LIVE = Path(__file__).resolve().parent / "data" / "live"
DRAW_LOCK = threading.Lock()
_lpips = None


def score(prediction, target, device_name):
    """PSNR and SSIM from metrics.py. LPIPS uses AlexNet, same as the report."""
    global _lpips
    import torch
    import lpips

    if _lpips is None:
        _lpips = lpips.LPIPS(net="alex")
        _lpips.eval()
    device = torch.device(device_name)
    _lpips = _lpips.to(device)
    pred = prediction.unsqueeze(0).to(device)
    truth = target.unsqueeze(0).to(device)
    distance = _lpips(pred * 2 - 1, truth * 2 - 1)
    numbers = image_metrics(
        target.permute(1, 2, 0).numpy(),
        prediction.permute(1, 2, 0).numpy(),
    )
    numbers["lpips"] = float(distance.detach())
    return numbers


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REPO), **kwargs)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/sample":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length))
            relative = body["image"]
            with DRAW_LOCK:
                frames, target, seconds, device = draw(relative)
                stem = Path(relative).stem
                save_png(frames[-1], LIVE / f"{stem}.png")
                numbers = score(frames[-1], target, device)
        except Exception as error:
            payload = json.dumps({"error": str(error)}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        payload = json.dumps({
            "url": f"data/live/{stem}.png",
            "seconds": round(seconds, 1),
            "device": device,
            "psnr": numbers["psnr"],
            "ssim": numbers["ssim"],
            "lpips": numbers["lpips"],
        }).encode()
        print(f"{relative}: {seconds:.1f}s on {device}", flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000/demo/index.html", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
