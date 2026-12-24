"""시연 웹페이지 서버. 실행: python app/server.py  →  http://127.0.0.1:8000

설정은 app/config.json (환경 변수 SEADRONE_WEIGHTS, SEADRONE_IMGSZ, SEADRONE_TILED, SEADRONE_DEVICE 로 덮어쓸 수 있다).
업로드한 사진은 메모리에서만 처리하고 디스크에 쓰지 않는다.
"""
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # 패키지를 몰래 설치하지 않게 (ultralytics 를 부르기 전에)
APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "scripts"))
EXAMPLES = ROOT / "data" / "demo_examples"
CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]

config = json.loads((APP / "config.json").read_text(encoding="utf-8"))
for key, env, cast in (("weights", "SEADRONE_WEIGHTS", str), ("imgsz", "SEADRONE_IMGSZ", int),
                       ("tiled", "SEADRONE_TILED", lambda v: v == "1"), ("device", "SEADRONE_DEVICE", str)):
    if env in os.environ:
        config[key] = cast(os.environ[env])

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
lock = threading.Lock()
model = None


def load_model():
    global model
    if model is None:
        import torch
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        if config["device"] == "auto":
            config["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        weights = ROOT / config["weights"]
        if not weights.is_file():  # 없는 이름을 ultralytics 가 내려받지 않게 먼저 확인한다
            raise RuntimeError(f"가중치 파일이 없다: {weights}")
        model = YOLO(weights)
    return model


def infer(image):
    """PIL RGB 이미지 -> [[class, conf, x1, y1, x2, y2], ...]"""
    from tiling import MAX_DET, predict_tiled

    def predict(arrays):
        results = load_model().predict(list(arrays), imgsz=config["imgsz"], conf=config["min_conf"],
                                       max_det=MAX_DET, device=config["device"], verbose=False, save=False)
        return [np.column_stack([r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                 r.boxes.xyxy.cpu().numpy()]).astype(np.float32) for r in results]

    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    with lock:
        load_model()
        boxes = predict_tiled(bgr, predict) if config["tiled"] else predict([bgr])[0]
    return [[int(b[0]), round(float(b[1]), 4), *(round(float(v), 1) for v in b[2:])] for b in boxes]


def open_image(data):
    """형식과 크기를 검사한 뒤 RGB 로 연다. 확장자가 아니라 내용으로 판별한다."""
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
        if image.width * image.height > config["max_pixels"]:
            raise HTTPException(413, "사진의 화소 수가 너무 큽니다.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, "JPEG 또는 PNG 사진만 올릴 수 있습니다.")


def respond(image):
    start = time.perf_counter()
    boxes = infer(image)
    return dict(width=image.width, height=image.height, boxes=boxes, classes=CLASSES,
                ms=round(1000 * (time.perf_counter() - start)))


def example_files():
    return sorted(EXAMPLES.glob("*.jpg"))


def example_notes():
    """예시마다 정답 수와 놓친 수 (prepare_examples.py 가 만든다). 파일 이름은 보내지 않는다."""
    path = EXAMPLES / "examples.json"
    notes = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    return [{k: v for k, v in n.items() if k != "file"} for n in notes]


@app.get("/")
def index():
    return FileResponse(APP / "index.html")


@app.get("/api/config")
def get_config():
    return dict(model_name=config["model_name"], default_conf=config["default_conf"], min_conf=config["min_conf"],
                max_conf=config["max_conf"], max_upload_mb=config["max_upload_mb"], examples=len(example_files()),
                notes=example_notes())


@app.get("/api/examples/{number}")
def get_example(number: int):
    files = example_files()
    if not 0 <= number < len(files):
        raise HTTPException(404, "없는 예시입니다.")
    return FileResponse(files[number], media_type="image/jpeg")


@app.post("/api/detect")
async def detect(request: Request):
    """요청 본문이 곧 사진 파일이다 (multipart 는 큰 파일을 임시 폴더에 쓰므로 쓰지 않는다)."""
    limit = config["max_upload_mb"] * 1024 * 1024
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise HTTPException(413, f"파일은 {config['max_upload_mb']}MB 까지 올릴 수 있습니다.")
    return await run_in_threadpool(lambda: respond(open_image(bytes(data))))


if __name__ == "__main__":
    import uvicorn

    load_model()
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SEADRONE_PORT", 8000)))
