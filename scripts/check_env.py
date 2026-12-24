"""환경 확인: GPU 인식 여부와 버전을 출력하고, GPU에서 실제 연산을 한 번 돌린다."""
import platform

import torch
import torchvision
import ultralytics

print(f"Python          : {platform.python_version()}")
print(f"PyTorch         : {torch.__version__}")
print(f"torchvision     : {torchvision.__version__}")
print(f"ultralytics     : {ultralytics.__version__}")
print(f"cuda available  : {torch.cuda.is_available()}")
print(f"CUDA (PyTorch)  : {torch.version.cuda}")

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU             : {p.name}")
    print(f"VRAM            : {p.total_memory / 1024**3:.2f} GiB")
    print(f"compute cap     : sm_{p.major}{p.minor}")
    print(f"arch list       : {torch.cuda.get_arch_list()}")

    # is_available()만으로는 커널 호환을 알 수 없어서 실제 연산을 실행한다.
    x = torch.randn(1, 3, 640, 640, device="cuda")
    y = torch.nn.Conv2d(3, 16, 3).cuda()(x)
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11]], device="cuda")
    scores = torch.tensor([0.9, 0.8], device="cuda")
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    print(f"GPU conv / NMS  : OK {tuple(y.shape)} / keep={keep.tolist()}")
