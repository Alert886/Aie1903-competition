"""Download the instructor's released inputs at the recorded revision."""
from pathlib import Path
from urllib.request import urlretrieve

REVISION = "3ff1092742e2b77ed0c87d0ceb1c20c1663fac28"
BASE = "https://raw.githubusercontent.com/AIE1903-DataCompetition-26AY/competition-data/"
folder = Path(__file__).resolve().parents[1] / "data"
folder.mkdir(exist_ok=True)
for name in ("train.csv", "test.csv"):
    target = folder / name
    if target.exists():
        print(f"Keeping existing {target}; notebook validates its contents.")
    else:
        urlretrieve(f"{BASE}{REVISION}/{name}", target)
        print(f"Downloaded {name}")
