import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data_utils

# =========================
# Feature Module: 连续时空物理量编码器
# =========================
class SpatioTemporalEncoder(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.W_t = nn.Linear(1, dim)
        self.W_s = nn.Linear(1, dim)

    def forward(self, dt, ds):
        t_enc = self.W_t(torch.log1p(dt).unsqueeze(-1))
        s_enc = self.W_s(torch.log1p(ds).unsqueeze(-1))
        return torch.cat([t_enc, s_enc], dim=-1)

# =========================
# Spatial Module: 自适应门控全局空间超图
# =========================
class GatedGlobalSpatialHypergraph(nn.Module):
    def __init__(self, feature_dim, incidence_matrix):
        super().__init__()
        self.register_buffer('H', incidence_matrix.float())
        D_v = self.H.sum(dim=1).clamp(min=1e-6)
        D_e = self.H.sum(dim=0).clamp(min=1e-6)

        self.register_buffer('inv_sqrt_D_v', torch.pow(D_v, -0.5))
        self.register_buffer('inv_D_e', 1.0 / D_e)

        self.theta = nn.Linear(feature_dim, feature_dim)
        self.act = nn.GELU()

        self.gate_proj = nn.Linear(feature_dim * 2, feature_dim)
        self.layer_norm = nn.LayerNorm(feature_dim)

    def forward(self, node_features):
        node_features_norm = node_features * self.inv_sqrt_D_v.unsqueeze(1)
        edge_feat = torch.matmul(self.H.T, node_features_norm) * self.inv_D_e.unsqueeze(1)
        node_feat_updated = torch.matmul(self.H, edge_feat) * self.inv_sqrt_D_v.unsqueeze(1)

        hgnn_out = self.act(self.theta(node_feat_updated))

        gate = torch.sigmoid(self.gate_proj(torch.cat([node_features, hgnn_out], dim=-1)))
        fused_features = gate * hgnn_out + (1 - gate) * node_features
        return self.layer_norm(fused_features)

# =========================
# World Model: Spatial-HGNN + Temporal-BiGRU
# =========================
ARCH_FLAGS = {"no_hgnn", "no_fine_gru", "no_intent_input", "no_hist_intent"}


def arch_ablation_flags(ablation):
    """Return architecture switches. Unknown names leave the full model."""
    if ablation in ARCH_FLAGS:
        return frozenset([ablation])
    if isinstance(ablation, str) and "+" in ablation:
        parts = [part for part in ablation.split("+") if part]
        if parts and all(part in ARCH_FLAGS for part in parts):
            return frozenset(parts)
    return frozenset()


class HSTWorldModel(nn.Module):
    def __init__(self, num_users, num_pois, incidence_matrix, intent_dim=8, hidden_dim=128,
                 use_intent_gate=False):
        super().__init__()
        self.poi_dim = 64

        self.user_embedding = nn.Embedding(num_users + 1, 32, padding_idx=num_users)
        self.weekday_embedding = nn.Embedding(8, 8, padding_idx=7)
        self.base_poi_embedding = nn.Embedding(num_pois + 1, self.poi_dim, padding_idx=num_pois)

        self.global_spatial_hgnn = GatedGlobalSpatialHypergraph(self.poi_dim, incidence_matrix)
        self.st_encoder = SpatioTemporalEncoder(dim=16)

        self.time_embedding = nn.Embedding(25, 16, padding_idx=24)
        self.intent_embedding = nn.Embedding(intent_dim + 1, 16, padding_idx=intent_dim)

        self.feature_dim = self.poi_dim + 16 + 8 + 16 + 2 + 32 + 32

        self.fine_gru = nn.GRU(self.feature_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.coarse_gru = nn.GRU(self.feature_dim, hidden_dim // 2, batch_first=True, bidirectional=True)

        self.gru_aggregation = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.history_to_intent = nn.Linear(hidden_dim, intent_dim)
        self.action_embedding = nn.Embedding(intent_dim + 1, 32, padding_idx=intent_dim)
        self.dynamics_fusion = nn.Sequential(
            nn.Linear(hidden_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.poi_proj = nn.Linear(hidden_dim, self.poi_dim)
        self.next_loc_head = nn.Linear(hidden_dim, 2)
        self.use_intent_gate = use_intent_gate
        self.intent_dim = intent_dim
        if use_intent_gate:
            self.intent_gate = nn.Linear(hidden_dim + 32 + intent_dim, 1)
            nn.init.zeros_(self.intent_gate.weight)
            nn.init.constant_(self.intent_gate.bias, -2.0)

    def forward(self, user_id, poi_seq, time_seq, weekday_seq, intent_seq, loc_seq, dt_seq, ds_seq, action_intent):
        u_emb = self.user_embedding(user_id).unsqueeze(1).expand(-1, poi_seq.size(1), -1)
        flags = getattr(self, "ablation_flags", None)
        if flags is None:
            flags = arch_ablation_flags(getattr(self, "ablation", "full"))

        base_poi = self.base_poi_embedding.weight[:-1]
        if "no_hgnn" in flags:
            global_poi_embs = base_poi
        else:
            global_poi_embs = self.global_spatial_hgnn(base_poi)
        padding_vector = torch.zeros(1, self.poi_dim, device=global_poi_embs.device)
        full_poi_embs = torch.cat([global_poi_embs, padding_vector], dim=0)

        seq_poi_embs = F.embedding(poi_seq, full_poi_embs)
        if "no_hist_intent" in flags:
            intent_seq = torch.full_like(intent_seq, self.intent_embedding.padding_idx)
        st_physics_emb = self.st_encoder(dt_seq, ds_seq)

        x = torch.cat([
            u_emb,
            seq_poi_embs,
            self.time_embedding(time_seq),
            self.weekday_embedding(weekday_seq),
            self.intent_embedding(intent_seq),
            loc_seq,
            st_physics_emb
        ], dim=-1)

        _, h2 = self.coarse_gru(x)
        if "no_fine_gru" in flags:
            h1 = h2
        else:
            fine_steps = int(getattr(self, "fine_steps", 3))
            _, h1 = self.fine_gru(x[:, -fine_steps:])
        h_gru_raw = torch.cat([h1[0], h1[1], h2[0], h2[1]], dim=-1)
        h_gru = self.gru_aggregation(h_gru_raw)

        pred_int = self.history_to_intent(h_gru)
        self.last_gate = None
        if "no_intent_input" in flags:
            world = h_gru
        else:
            a = self.action_embedding(action_intent)
            fused = self.dynamics_fusion(torch.cat([h_gru, a], dim=-1))
            if self.use_intent_gate:
                confidence = torch.softmax(pred_int, dim=-1)
                gate = torch.sigmoid(self.intent_gate(torch.cat([h_gru, a, confidence], dim=-1)))
                self.last_gate = gate
                world = gate * fused + (1.0 - gate) * h_gru
            else:
                world = fused

        pred_loc = self.next_loc_head(world)
        poi_query = self.poi_proj(world)

        pred_poi = torch.matmul(poi_query, full_poi_embs[:-1].T)
        return pred_int, pred_loc, pred_poi

    @torch.no_grad()
    def rollout(self, user_id, poi_seq, time_seq, weekday_seq, intent_seq, loc_seq, dt_seq, ds_seq,
                actions, poi_lat, poi_lon, poi_intent, lat_mean, lat_std, lon_mean, lon_std,
                action_source="given"):
        """Roll the one-step transition forward.

        ``actions`` is [batch, steps]. Each column is the intent fed into the
        state at that future step. It is an input, not the intent head output.
        A simulated step advances the clock by one hour. The place appended to
        the window is the highest-scoring place, with that place's own
        coordinates and category. Call ``eval()`` before comparing two action
        sequences; dropout would make them differ for unrelated reasons.
        """
        poi_seq = poi_seq.clone()
        time_seq = time_seq.clone()
        weekday_seq = weekday_seq.clone()
        intent_seq = intent_seq.clone()
        loc_seq = loc_seq.clone()
        dt_seq = dt_seq.clone()
        hour_abs = -dt_seq
        steps = actions.size(1)
        chosen_poi, used_action, loc_head, place_intent, gate_means = [], [], [], [], []

        for step in range(steps):
            action = actions[:, step]
            if action_source == "last_place":
                action = intent_seq[:, -1]
            pred_int, pred_loc, pred_poi = self.forward(
                user_id, poi_seq, time_seq, weekday_seq, intent_seq, loc_seq, dt_seq, ds_seq, action
            )
            if action_source == "predicted":
                action = pred_int.argmax(dim=-1)
                _, pred_loc, pred_poi = self.forward(
                    user_id, poi_seq, time_seq, weekday_seq, intent_seq, loc_seq, dt_seq, ds_seq, action
                )
            nxt = pred_poi.argmax(dim=-1)
            raw_lat = poi_lat[nxt]
            raw_lon = poi_lon[nxt]
            norm_loc = torch.stack((
                (raw_lat - lat_mean) / lat_std,
                (raw_lon - lon_mean) / lon_std,
            ), dim=-1)
            last_hour = time_seq[:, -1]
            real_hour = torch.where(last_hour >= 24, torch.zeros_like(last_hour), last_hour)
            new_hour = (real_hour + 1) % 24
            wrapped = real_hour + 1 >= 24
            last_weekday = weekday_seq[:, -1]
            new_weekday = torch.where(
                last_weekday >= 7,
                last_weekday,
                torch.where(wrapped, (last_weekday + 1) % 7, last_weekday),
            )
            observed_intent = poi_intent[nxt]

            poi_seq = torch.cat((poi_seq[:, 1:], nxt.unsqueeze(1)), dim=1)
            time_seq = torch.cat((time_seq[:, 1:], new_hour.unsqueeze(1)), dim=1)
            weekday_seq = torch.cat((weekday_seq[:, 1:], new_weekday.unsqueeze(1)), dim=1)
            intent_seq = torch.cat((intent_seq[:, 1:], observed_intent.unsqueeze(1)), dim=1)
            loc_seq = torch.cat((loc_seq[:, 1:], norm_loc.unsqueeze(1)), dim=1)
            hour_abs = torch.cat((hour_abs[:, 1:], hour_abs[:, -1:] + 1), dim=1)
            dt_seq = (hour_abs[:, -1:] - hour_abs).abs()

            lat = loc_seq[..., 0] * lat_std + lat_mean
            lon = loc_seq[..., 1] * lon_std + lon_mean
            ds_seq = _haversine_km(lat, lon, lat[:, -1:], lon[:, -1:])

            chosen_poi.append(nxt)
            used_action.append(action)
            loc_head.append(pred_loc)
            place_intent.append(observed_intent)
            if getattr(self, "last_gate", None) is not None:
                gate_means.append(float(self.last_gate.detach().mean()))
            del pred_int

        result = {
            "poi": torch.stack(chosen_poi, dim=1),
            "action": torch.stack(used_action, dim=1),
            "loc_head": torch.stack(loc_head, dim=1),
            "place_intent": torch.stack(place_intent, dim=1),
        }
        if gate_means:
            result["gate_mean"] = float(sum(gate_means) / len(gate_means))
        return result


def _haversine_km(lat1, lon1, lat2, lon2):
    scale = math.pi / 180.0
    lat1, lon1, lat2, lon2 = lat1 * scale, lon1 * scale, lat2 * scale, lon2 * scale
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    return 6371.0 * 2 * torch.atan2(torch.sqrt(a), torch.sqrt((1 - a).clamp(min=0)))

class TrajDataset(data_utils.Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]