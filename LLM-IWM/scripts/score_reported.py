"""Score visit frequency, the one-step model, and the optional departure count.

Ranks are pessimistic. The next intent is not an input of the reported model.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.common import ROOT, require_data

from main import getData
from models.LLMiwm import LLMiwm
from models.scoring import dirichlet_alpha, pessimistic_rank
from models.utils import map_category_to_intent

KEYS = ("ACC@1", "ACC@5", "ACC@10", "MRR")


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "ACC@1": float(np.mean(ranks <= 1)),
        "ACC@5": float(np.mean(ranks <= 5)),
        "ACC@10": float(np.mean(ranks <= 10)),
        "MRR": float(np.mean(1.0 / ranks)),
    }


def transitions_of(model):
    tables = {}
    for user, hist in model.longs.items():
        ordered = sorted(hist, key=lambda item: item[1])
        outgoing = {}
        previous = None
        for poi, _ in ordered:
            if previous is not None:
                bucket = outgoing.setdefault(previous, {})
                bucket[poi] = bucket.get(poi, 0) + 1
            previous = poi
        tables[user] = outgoing
    return tables


def prepare(city, weights, ablation):
    model = LLMiwm(seed=0, protocol="full", ablation=ablation, epochs=50, patience=10)
    data = getData(city, None)
    model.datasetName = city
    model.longs, model.val_recents, model.val_targets, model.recents, model.targets, model.poiInfos, model.traj2u = data
    model.longs = {str(key): value for key, value in model.longs.items()}
    model.traj2u = {key: str(value) for key, value in model.traj2u.items()}
    for poi in model.poiInfos:
        model.poiInfos[poi]["intent"] = map_category_to_intent(model.poiInfos[poi]["category"])
    model.prepare_statistics()
    model.load_world_model(weights)
    model.world_model.eval()
    return model


def score(city, weights, ablation):
    model = prepare(city, weights, ablation)
    poi_ids = list(model.poiInfos.keys())
    vocab = len(poi_ids)
    position = {poi: index for index, poi in enumerate(poi_ids)}
    poi_index = np.array([model.poi2id[poi] for poi in poi_ids], dtype=np.int64)
    outgoing = transitions_of(model)
    log_hist = {}
    for user, counts in model.user_poi_pref.items():
        total_user = sum(counts.values())
        alpha = dirichlet_alpha(model.total_checkins, total_user, vocab)
        values = np.array([(counts.get(poi, 0) + alpha) / (total_user + alpha * vocab) for poi in poi_ids])
        log_hist[user] = np.log(np.maximum(values, 1e-12))
    alpha_empty = dirichlet_alpha(model.total_checkins, 0, vocab)
    empty = np.full(vocab, alpha_empty / (alpha_empty * vocab))
    log_empty = np.log(np.maximum(empty, 1e-12))

    hist_ranks, place_ranks, habit_ranks = [], [], []
    checked = False
    for traj, target in model.targets.items():
        history = model.recents.get(traj, [])
        gt_pos = position.get(target[0])
        if not history or gt_pos is None:
            hist_ranks.append(vocab)
            place_ranks.append(vocab)
            habit_ranks.append(vocab)
            continue
        user = model.traj2u[traj]
        counts = model.user_poi_pref.get(user, {})
        user_total = sum(counts.values())
        user_unique = len(counts)
        base_log = log_hist.get(user, log_empty)
        user_index = model.user2id.get(user, len(model.user2id))
        user_tensor = torch.tensor([user_index], dtype=torch.long, device=model.device)
        temperature = max(1.0, min(2.0, 1.0 + (user_unique / (user_total + 1e-6))))
        with torch.no_grad():
            tensors = model.sequence_to_tensors(history, target_intent=0)
            batch = [item.unsqueeze(0).to(model.device) for item in tensors]
            _, _, pred_poi = model.world_model(user_tensor, *batch)
            if ablation == "no_intent_input" and not checked:
                second = model.sequence_to_tensors(history, target_intent=1)
                second_batch = [item.unsqueeze(0).to(model.device) for item in second]
                _, _, pred_other = model.world_model(user_tensor, *second_batch)
                spread = float(torch.max(torch.abs(pred_poi - pred_other)))
                if spread > 1e-5:
                    raise SystemExit(f"intent input still changes the place logits, spread {spread}")
                checked = True
            probs = F.softmax(pred_poi[0] / temperature, dim=-1).detach().cpu().numpy()
        log_wm = np.log(np.maximum(probs[poi_index], 1.0 / vocab))
        conf_hist = 1 - np.exp(-user_total / (user_unique + 1e-6))
        conf_wm = 1 - (-np.sum(probs * np.log(probs + 1e-12))) / np.log(vocab + 1e-12)
        base_total = conf_hist + conf_wm + 1e-12
        place = (conf_hist / base_total) * base_log + (conf_wm / base_total) * log_wm
        departures = outgoing.get(user, {}).get(history[-1][0], {})
        habit = np.zeros(vocab, dtype=np.float64)
        total_out = 0
        for poi, count in departures.items():
            pos = position.get(poi)
            if pos is None:
                continue
            habit[pos] = count
            total_out += count
        unique_out = int(np.sum(habit > 0))
        conf_habit = 0.0 if total_out == 0 else 1 - np.exp(-total_out / (unique_out + 1e-6))
        total = conf_hist + conf_wm + conf_habit + 1e-12
        habit_score = (conf_hist * base_log + conf_wm * log_wm + conf_habit * np.log1p(habit)) / total
        hist_ranks.append(int(pessimistic_rank(base_log, gt_pos)))
        place_ranks.append(int(pessimistic_rank(place, gt_pos)))
        habit_ranks.append(int(pessimistic_rank(habit_score, gt_pos)))

    return {
        "city": city,
        "ablation": ablation,
        "n": len(model.targets),
        "vocab": vocab,
        "rank_ties": "pessimistic",
        "hist_only": metrics(hist_ranks),
        "hist_wm": metrics(place_ranks),
        "hist_wm_departure": metrics(habit_ranks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", choices=["nyc", "tky"], required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--ablation", default="no_intent_input")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    require_data(args.city)
    payload = score(args.city, args.weights, args.ablation)
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
