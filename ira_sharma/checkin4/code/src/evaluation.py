"""Full-scene confusion counts, class-balanced F1 and boundary metrics."""
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation
from .settings import *

def test_metrics(tn, fp, fn, tp):
    bloom_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    water_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    return {'macro_f1': (bloom_f1 + water_f1) / 2, 'bloom_iou': tp / (tp + fp + fn) if tp + fp + fn else np.nan, 'precision': tp / (tp + fp) if tp + fp else np.nan, 'recall': tp / (tp + fn) if tp + fn else np.nan}

def water_boundary(mask, usable):
    edge = np.zeros_like(mask, dtype=bool)
    for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
        change = usable[a] & usable[b] & (mask[a] != mask[b])
        edge[a] |= change & mask[a]
        edge[b] |= change & mask[b]
    return edge

def scene_boundary_f1(pred, ref, usable):
    ref_edge = water_boundary(ref, usable)
    if not ref_edge.any():
        return np.nan
    pred_edge = water_boundary(pred, usable)
    if not pred_edge.any():
        return 0.0
    precision = binary_dilation(ref_edge, structure=one_pixel)[pred_edge].mean()
    recall = binary_dilation(pred_edge, structure=one_pixel)[ref_edge].mean()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

@torch.inference_mode()
def scene_probabilities(model, fold, scene):
    model.eval()
    assert model.in_ch in (N_BANDS, 2 * N_BANDS), model.in_ch
    median = scene['water_median'] if model.in_ch == 2 * N_BANDS else None
    x = torch.from_numpy(fold.normalize(scene['image'], median)[None]).to(DEVICE)
    return model(x)[0].sigmoid().float().cpu().numpy()

def eval_items(fold, key, context):
    cache = fold.__dict__.setdefault('eval_cache', {})
    if (key, context, str(DEVICE)) not in cache:
        cache[key, context, str(DEVICE)] = [dict(scene=s, usable=torch.from_numpy(s['usable']).to(DEVICE), ref=torch.from_numpy(s['ref']).to(DEVICE), x=torch.from_numpy(fold.normalize(s['image'], s['water_median'] if context else None)[None]).to(DEVICE)) for s in fold.scenes[key]]
    return cache[key, context, str(DEVICE)]

@torch.inference_mode()
def item_probabilities(model, item):
    model.eval()
    assert model.in_ch in (N_BANDS, 2 * N_BANDS), model.in_ch
    return model(item['x'])[0].sigmoid().float()

def roughness_terms(prob, usable):
    total, pairs = (prob.new_zeros(()), 0)
    for a, b in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
        valid = usable[a] & usable[b]
        total = total + (prob[a] - prob[b]).abs()[valid].sum()
        pairs = pairs + valid.sum()
    return (total, pairs)

def validate_full_scenes(model, fold, cutoffs=(MODEL_PROB_CUTOFF,)):
    counts = torch.zeros((len(cutoffs), 4), dtype=torch.int64, device=DEVICE)
    rough, pairs = (torch.zeros((), device=DEVICE), 0)
    for item in eval_items(fold, 'validation', model.in_ch == 2 * N_BANDS):
        prob = item_probabilities(model, item)
        usable = item['usable']
        p, target = (prob[usable], item['ref'][usable].long())
        for i, c in enumerate(cutoffs):
            counts[i] += torch.bincount(2 * target + (p >= c).long(), minlength=4)
        total, n_pairs = roughness_terms(prob, usable)
        rough, pairs = (rough + total, pairs + n_pairs)
    roughness = float(rough) / max(int(pairs), 1)
    out = []
    for tn, fp, fn, tp in counts.cpu().tolist():
        m = test_metrics(tn, fp, fn, tp)
        n = max(tn + fp + fn + tp, 1)
        out.append({'val_macro_f1': m['macro_f1'], 'val_bloom_iou': tp / max(tp + fp + fn, 1), 'val_predicted_positive_pct': 100 * (tp + fp) / n, 'val_reference_positive_pct': 100 * (tp + fn) / n, 'val_roughness': roughness})
    return out

def scene_counts(prob, item, cutoff):
    pred = prob >= cutoff
    usable = item['usable']
    tn, fp, fn, tp = torch.bincount(2 * item['ref'][usable].long() + pred[usable].long(), minlength=4).tolist()
    return ((tn, fp, fn, tp), pred)

def test_full_scenes(model, fold, meta, cutoffs, key='test', keep=()):
    rows, kept = ([], {})
    for item in eval_items(fold, key, model.in_ch == 2 * N_BANDS):
        s = item['scene']
        prob = item_probabilities(model, item)
        if s['filename'] in keep:
            kept[s['filename']] = np.round(prob.cpu().numpy() * 255).astype(np.uint8)
        usable, ref = (s['usable'], s['ref'])
        for name, c in cutoffs.items():
            (tn, fp, fn, tp), pred = scene_counts(prob, item, c)
            pred = pred.cpu().numpy()
            n = tn + fp + fn + tp
            rows.append({**meta, 'cutoff_rule': name, 'prob_cutoff': c, 'filename': s['filename'], 'date_utc': s['date_utc'], 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, **test_metrics(tn, fp, fn, tp), 'boundary_f1': scene_boundary_f1(pred, ref, usable), 'reference_pct': 100 * (tp + fn) / n, 'extra_flagged_pct': 100 * fp / n, 'predicted_positive_pct': 100 * (tp + fp) / n})
    return (pd.DataFrame(rows), kept)

def summarize(scenes):
    out = []
    for keys, g in scenes.groupby(['cutoff_rule', 'prob_cutoff']):
        tn, fp, fn, tp = [int(g[c].sum()) for c in ['tn', 'fp', 'fn', 'tp']]
        n = tn + fp + fn + tp
        out.append({'cutoff_rule': keys[0], 'prob_cutoff': keys[1], 'test_scenes': len(g), **test_metrics(tn, fp, fn, tp), 'mean_boundary_f1': g.boundary_f1.mean(), 'boundary_scenes': int(g.boundary_f1.notna().sum()), 'reference_pct': 100 * (tp + fn) / n, 'extra_flagged_pct': 100 * fp / n, 'predicted_positive_pct': 100 * (tp + fp) / n})
    return out

def checkpoint_counts(model, fold):
    rows = []
    for key in [k for k in ('test', 'dev') if k in fold.scenes]:
        for item in eval_items(fold, key, model.in_ch == 2 * N_BANDS):
            s = item['scene']
            (tn, fp, fn, tp), pred = scene_counts(item_probabilities(model, item), item, MODEL_PROB_CUTOFF)
            boundary = scene_boundary_f1(pred.cpu().numpy(), s['ref'], s['usable']) if key == 'test' else np.nan
            rows.append(dict(scene_set=key, filename=s['filename'], tn=tn, fp=fp, fn=fn, tp=tp, boundary_f1=boundary))
    return rows
