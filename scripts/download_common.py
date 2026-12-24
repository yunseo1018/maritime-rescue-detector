"""데이터 스크립트들이 같이 쓰는 상수."""
from pathlib import Path

REPO = "dronefreak/SeaDronesSee"
REVISION = "234db521d5be5f2509f55bf67a1200885f4cb103"
PROJECT = Path(__file__).resolve().parents[1]
DEST = PROJECT / "data" / "SeaDronesSee"
DATA_ROOT = DEST / "data"  # images/ 와 labels/ 가 있는 폴더
SPLITS = ("train", "val")
CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
