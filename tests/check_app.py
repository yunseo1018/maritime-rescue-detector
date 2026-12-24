"""서버를 CPU 로 띄워 실제 HTTP 로 검사한다. 가중치와 데이터가 있어야 해서 단위 테스트와 따로 둔다.

실행: .\\.venv\\Scripts\\python.exe tests\\check_app.py
"""
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"


def post(data):
    return requests.post(f"{URL}/api/detect", data=data, timeout=120)


def png(width, height):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (20, 60, 90)).save(buffer, "PNG")
    return buffer.getvalue()


def files_under(folder):
    return {p for p in folder.rglob("*") if p.is_file()}


def main():
    env = {**os.environ, "SEADRONE_DEVICE": "cpu", "SEADRONE_PORT": "8765", "CUDA_VISIBLE_DEVICES": "-1"}
    with tempfile.TemporaryDirectory() as temp:  # 서버의 임시 폴더를 따로 주고 비어 있는지 본다
        env.update(TEMP=temp, TMP=temp)
        server = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py")], cwd=ROOT, env=env)
        try:
            for _ in range(120):
                try:
                    config = requests.get(f"{URL}/api/config", timeout=2).json()
                    break
                except requests.ConnectionError:
                    time.sleep(1)
            assert config["examples"] == 6, config
            page = requests.get(URL, timeout=10).text
            assert "최종 판단은 사람이 합니다" in page
            assert "http://" not in page and "https://" not in page, "외부 주소가 있다"

            before = files_under(ROOT / "app") | files_under(ROOT / "data" / "demo_examples") | files_under(Path(temp))
            example = requests.get(f"{URL}/api/examples/0", timeout=30).content
            assert len(example) > 100 * 1024
            r = post(example)
            assert r.status_code == 200, r.text
            body = r.json()
            swimmers = [b for b in body["boxes"] if b[0] == 0 and b[1] >= config["default_conf"]]
            boats = [b for b in body["boxes"] if b[0] == 1 and b[1] >= config["default_conf"]]
            print(f"예시 1: 수영자 {len(swimmers)}, 보트 {len(boats)}, {body['width']}x{body['height']}, {body['ms']}ms(CPU)")
            assert swimmers
            assert len(config["notes"]) == 6

            for data, expected, label in [(b"not an image", 415, "글자 파일"), (b"", 415, "빈 파일"),
                                          (b"GIF89a" + b"0" * 100, 415, "GIF"),
                                          (b"0" * (config["max_upload_mb"] * 1024 * 1024 + 1), 413, "용량 초과"),
                                          (png(9000, 6000), 413, "화소 초과")]:
                got = post(data).status_code
                print(f"{label}: {got}")
                assert got == expected, (label, got)
            assert post(png(320, 240)).status_code == 200
            assert requests.get(f"{URL}/api/examples/99", timeout=10).status_code == 404

            after = files_under(ROOT / "app") | files_under(ROOT / "data" / "demo_examples") | files_under(Path(temp))
            new = [p for p in after - before if p.suffix != ".pyc"]
            assert not new, f"서버가 파일을 남겼다: {new}"
            assert not (ROOT / "runs" / "detect" / "predict").exists()
            print("APP CHECK OK")
        finally:
            server.terminate()  # 이 검사가 띄운 서버만 끝낸다
            server.wait(timeout=30)


if __name__ == "__main__":
    main()
