"""Ranking-score pieces shared by training-time evaluation and CPU ablations.

The distance penalty is the squared Haversine term from the paper. It is
applied only when the caller asks for it. Historical probabilities use the
same Dirichlet alpha as LLMiwm.runeach.
"""
import math

import numpy as np

MIN_SIGMA_KM = 0.5


def dirichlet_alpha(total_checkins, user_visits, vocab):
    volume = max(1.0, float(total_checkins) / 100000.0)
    return volume / math.sqrt(float(user_visits) + float(vocab) + 1e-6)


def hist_probability(count, user_visits, alpha, vocab):
    return (float(count) + alpha) / (float(user_visits) + alpha * float(vocab))


def gaussian_penalty(distance_km, sigma_km):
    sigma = max(float(sigma_km), 1e-6)
    return - (float(distance_km) / sigma) ** 2


def confidence_weights(kappa_hist, kappa_wm, kappa_llm, mode="adaptive"):
    if mode == "equal":
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    if mode == "no_llm":
        total = float(kappa_hist) + float(kappa_wm) + 1e-12
        return (float(kappa_hist) / total, float(kappa_wm) / total, 0.0)
    total = float(kappa_hist) + float(kappa_wm) + float(kappa_llm) + 1e-12
    return (
        float(kappa_hist) / total,
        float(kappa_wm) / total,
        float(kappa_llm) / total,
    )


def fuse_log_scores(log_hist, log_wm, log_llm, weights, penalty, use_penalty):
    distance_term = float(penalty) if use_penalty else 0.0
    weight_hist, weight_wm, weight_llm = weights
    return (
        weight_hist * (float(log_hist) + distance_term)
        + weight_wm * (float(log_wm) + distance_term)
        + weight_llm * float(log_llm)
    )


def pessimistic_rank(scores, gt_index):
    """1-based rank. Ties are counted against the ground truth.

    A unique best score has rank 1. If several places share the top score,
    none of them receives rank 1.
    """
    scores = np.asarray(scores, dtype=np.float64)
    gt = scores[int(gt_index)]
    n_higher = int(np.sum(scores > gt))
    n_equal = int(np.sum(scores == gt))
    return n_higher + n_equal


def fit_activity_sigmas(user_sequences, poi_lat, poi_lon, poi_intent, min_sigma_km=MIN_SIGMA_KM):
    """85th percentile of arrival-hop distances, floored at min_sigma_km.

    user_sequences maps a user id to a time-ordered list of POI ids.
    The hop is attributed to the intent of the arrival POI.
    """
    from models.utils import haversine_distance

    grouped = {}
    all_hops = []
    for user, seq in user_sequences.items():
        for left, right in zip(seq, seq[1:]):
            if left not in poi_lat or right not in poi_lat:
                continue
            dist = haversine_distance(poi_lat[left], poi_lon[left], poi_lat[right], poi_lon[right])
            all_hops.append(dist)
            key = (user, poi_intent.get(right, "Other"))
            grouped.setdefault(key, []).append(dist)

    if all_hops:
        fallback = max(float(np.percentile(np.asarray(all_hops), 85)), float(min_sigma_km))
    else:
        fallback = float(min_sigma_km)

    table = {}
    for key, dists in grouped.items():
        percentile = float(np.percentile(np.asarray(dists, dtype=np.float64), 85))
        table[key] = max(percentile, float(min_sigma_km))
    return table, fallback
