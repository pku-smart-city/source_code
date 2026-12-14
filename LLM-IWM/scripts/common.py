"""Shared setup for the reported one-step model.

The reported score uses visit frequency and the place distribution.
It does not call a language model and does not apply a distance penalty.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TQDM_DISABLE", "1")


def require_data(city):
    prefix = "NYC" if city == "nyc" else "TKY"
    missing = []
    for split in ("train", "val", "test"):
        path = os.path.join(ROOT, "data", city, f"{prefix}_{split}.csv")
        if not os.path.isfile(path):
            missing.append(path)
    if missing:
        raise SystemExit(
            "Missing check-in files. Place the public Foursquare splits under data/.\n"
            + "\n".join(missing)
        )
