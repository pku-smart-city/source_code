"""Train the reported model: past check-ins only, no next-intent input.

Example:
  python scripts/train_reported.py --city nyc --seed 0
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.common import ROOT, require_data

from main import getData
from models.LLMiwm import LLMiwm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", choices=["nyc", "tky"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ablation", default="no_intent_input")
    args = parser.parse_args()
    require_data(args.city)

    folder = os.path.join(ROOT, "checkpoints", args.city, args.ablation, f"seed{args.seed}")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, "dual_stream_wm_weights.pth")
    if os.path.exists(dest):
        print(f"weights already exist: {dest}")
        return

    model = LLMiwm(seed=args.seed, protocol="full", ablation=args.ablation, epochs=50, patience=10)
    model.train_only = True
    model.run(getData(args.city, None), args.city, "full")
    if args.ablation == "no_intent_input" and model.world_model.ablation != "no_intent_input":
        raise SystemExit("training did not keep no_intent_input")
    shutil.copy(os.path.join(model.save_dir, "dual_stream_wm_weights.pth"), dest)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
