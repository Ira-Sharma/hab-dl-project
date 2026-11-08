import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn


PROJECT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'scripts' else Path('D:/Algal Bloom/d3motr1x')
FEATURES = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'NDCI']
SEEDS = [11, 22, 33]
CONDITIONS = ['clean', 'gain_minus10pct', 'gain_plus10pct', 'noise_1pct_iqr', 'noise_5pct_iqr', 'gain_plus10_noise5']


class OverfitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(9, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 32))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


def perturb(x, condition, scale, seed):
    if condition == 'clean':
        return x.copy()
    out = x.copy()
    gain = .9 if condition == 'gain_minus10pct' else (1.1 if condition in ['gain_plus10pct', 'gain_plus10_noise5'] else 1.)
    noise = .01 if condition == 'noise_1pct_iqr' else (.05 if condition in ['noise_5pct_iqr', 'gain_plus10_noise5'] else 0.)
    out[:, :8] *= gain
    if noise:
        out[:, :8] += np.random.default_rng(seed).normal(size=(len(x), 8)) * scale[:8] * noise
        out[:, :8] = np.maximum(out[:, :8], 0)
    old_ratio = (x[:, 3] - x[:, 2]) / np.maximum(x[:, 3] + x[:, 2], 1e-8)
    new_ratio = (out[:, 3] - out[:, 2]) / np.maximum(out[:, 3] + out[:, 2], 1e-8)
    out[:, 8] = np.clip(x[:, 8] + new_ratio - old_ratio, -1, 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, default=PROJECT / 'results/27_taihu_baseline')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/30_robustness')
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    protocol = {'question': 'Does deliberate extended fitting followed by training-only nuisance-subspace removal improve sensitivity/accuracy under synthetic imaging perturbations?', 'seeds': SEEDS, 'overfit_steps': args.steps, 'early_snapshot_step': 600, 'batch_size': 256, 'optimizer': 'Adam lr=0.001; no weight decay', 'latent_size': 32, 'removed_dimensions': 2, 'posthoc_head': 'Ridge alpha=10 on full, nuisance-removed and random-removed latents; equal-month weights', 'conditions': CONDITIONS, 'noise_draws': 3, 'noise_scale': 'Per-band IQR from training cells only', 'ndci': 'Preserve stored mean NDCI at clean input; update only by change in coarse B5/B4 ratio under perturbation', 'fit_years': [2021, 2022, 2023], 'development_evaluation_year': 2024, 'excluded_year': 2025, 'evaluation_status': '2024 has already been scored; this is exploratory development stress testing, not independent final validation', 'basis_fit': 'Frozen extended-fit image encoder; leading 2 right singular vectors of paired training latent differences under specified synthetic nuisances; no evaluation targets used', 'controls': ['Original neural head', 'Full-latent refitted ridge head', 'Random 2-dimensional subspace removal with identical ridge head', 'Simple spectral ridge', 'Previously fitted supervised/shared-private/distillation/curriculum students'], 'limitations': ['Aggregate spectral-feature perturbations, not cloud simulation or calibrated sensor errors', 'Reference labels held fixed by experimental assumption, not physical verification', 'No field HAB labels or bloom detection', 'No proof of biologically meaningful factor separation', 'No unseen-lake claim', 'Shared/private climate decomposition and posthoc synthetic-nuisance decomposition are distinct methods'], 'stop_rule': 'Fixed budget; report every method even when decomposition fails; no evaluation-based model or severity selection'}
    (out / '30_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    spec = importlib.util.spec_from_file_location('baseline28', PROJECT / 'scripts/28_taihu_hypothesis_baseline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    d = pd.read_csv(args.baseline / '27_lake_only_samples.csv')
    train = d.loc[d.split.eq('train')].reset_index(drop=True)
    evaluation = d.loc[d.split.eq('evaluation')].reset_index(drop=True)
    assert set(train.month.str[:4]) == {'2021', '2022', '2023'}
    assert set(evaluation.month.str[:4]) == {'2024'}
    xt, xe = train[FEATURES].to_numpy(), evaluation[FEATURES].to_numpy()
    yt, ye = train.log_chl.to_numpy(), evaluation.log_chl.to_numpy()
    scale = np.quantile(xt, .75, axis=0) - np.quantile(xt, .25, axis=0)
    sx, sy = StandardScaler().fit(xt), StandardScaler().fit(yt[:, None])
    xs = sx.transform(xt).astype(np.float32)
    ys = sy.transform(yt[:, None]).ravel().astype(np.float32)
    months = evaluation.month.to_numpy()
    weights = module.balanced_weights(train.month.to_numpy())
    probability = weights / weights.sum()
    arrays = {condition: [perturb(xe, condition, scale, 900 + draw) for draw in range(3 if 'noise' in condition else 1)] for condition in CONDITIONS}
    np.savez_compressed(out / '30_perturbation_inputs.npz', **{condition + '_' + str(i): a for condition, values in arrays.items() for i, a in enumerate(values)}, row_month=evaluation.month.to_numpy(dtype=str), row_cx=evaluation.cx.to_numpy(), row_cy=evaluation.cy.to_numpy(), training_iqr=scale)
    rows, history, snapshots = [], [], []
    baseline_predictions = pd.read_csv(args.baseline / '28_predictions_2024.csv')

    def score(method, seed, predict, xclean=xe):
        clean = predict(xclean)
        for condition, values in arrays.items():
            for draw, a in enumerate(values):
                pred = predict(a)
                assert np.isfinite(pred).all()
                for month in sorted(set(months)):
                    keep = months == month
                    rows.append({'method': method, 'seed': seed, 'condition': condition, 'draw': draw, 'month': month, 'cells': int(keep.sum()), 'log_mse': float(np.mean((pred[keep] - ye[keep]) ** 2)), 'log_mae': float(np.mean(np.abs(pred[keep] - ye[keep]))), 'prediction_drift_mse': float(np.mean((pred[keep] - clean[keep]) ** 2))})
        return clean

    ridge = Ridge(alpha=10).fit(sx.transform(xt), yt, sample_weight=weights)
    clean_ridge = score('Spectral_ridge', 0, lambda x: ridge.predict(sx.transform(x)))
    expected = baseline_predictions.loc[baseline_predictions.method.eq('Spectral_ridge'), 'prediction_log_chl'].to_numpy()
    assert np.allclose(clean_ridge, expected, atol=1e-8)
    for seed in SEEDS:
        for method in module.METHODS:
            checkpoint = torch.load(args.baseline / f'28_{method}_seed{seed}.pt', map_location='cpu', weights_only=False)
            model = module.Student(9, len(checkpoint['climate_columns']))
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()

            def prior_predict(x, m=model, cp=checkpoint):
                with torch.no_grad():
                    return m(torch.tensor((x - cp['image_mean']) / cp['image_scale'], dtype=torch.float32)).numpy() * cp['target_scale'][0] + cp['target_mean'][0]

            clean = score(method, seed, prior_predict)
            expected = baseline_predictions.loc[baseline_predictions.method.eq(method) & baseline_predictions.seed.eq(seed), 'prediction_log_chl'].to_numpy()
            assert np.allclose(clean, expected, atol=2e-6)
        print('Reproduced prior models and stressed seed', seed, flush=True)
    tx, ty = torch.tensor(xs), torch.tensor(ys)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = OverfitNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)

        def predict_raw(x):
            with torch.no_grad():
                return model(torch.tensor(sx.transform(x), dtype=torch.float32)).numpy() * sy.scale_[0] + sy.mean_[0]

        for step in range(1, args.steps + 1):
            model.train()
            idx = rng.choice(len(train), 256, replace=True, p=probability)
            loss = ((model(tx[idx]) - ty[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 300 == 0 or step == args.steps:
                model.eval()
                pred = predict_raw(xt)
                per_month = pd.DataFrame({'month': train.month, 'error': (pred - yt) ** 2}).groupby('month').error.mean()
                history.append({'seed': seed, 'step': step, 'train_log_mse': float(per_month.mean())})
                print('Extended fit', seed, step, 'train MSE', round(float(per_month.mean()), 5), flush=True)
            if step in [600, args.steps]:
                model.eval()
                pred = predict_raw(xe)
                mse = pd.DataFrame({'month': months, 'error': (pred - ye) ** 2}).groupby('month').error.mean().mean()
                snapshots.append({'seed': seed, 'step': step, 'train_log_mse': history[-1]['train_log_mse'], 'evaluation_log_mse': float(mse), 'generalization_gap': float(mse - history[-1]['train_log_mse'])})
        model.eval()
        score('Overfit_original_head', seed, predict_raw)

        def latent(x):
            with torch.no_grad():
                return model.encoder(torch.tensor(sx.transform(x), dtype=torch.float32)).numpy()

        z = latent(xt)
        differences = []
        for condition in CONDITIONS[1:]:
            differences.append(latent(perturb(xt, condition, scale, 700 + seed)) - z)
        differences = np.concatenate(differences)
        _, singular, vt = np.linalg.svd(differences, full_matrices=False)
        nuisance_basis = vt[:2].T
        nuisance_projection = np.eye(32) - nuisance_basis @ nuisance_basis.T
        random_basis, _ = np.linalg.qr(np.random.default_rng(seed + 500).normal(size=(32, 2)))
        random_projection = np.eye(32) - random_basis @ random_basis.T
        projections = {'Overfit_full_latent_ridge': np.eye(32), 'Overfit_nuisance_removed': nuisance_projection, 'Overfit_random_removed': random_projection}
        fitted_heads = {}
        for method, projection in projections.items():
            projected = z @ projection
            normalizer = StandardScaler().fit(projected)
            head = Ridge(alpha=10).fit(normalizer.transform(projected), yt, sample_weight=weights)

            def latent_predict(x, proj=projection, norm=normalizer, h=head):
                return h.predict(norm.transform(latent(x) @ proj))

            score(method, seed, latent_predict)
            fitted_heads[method] = {'projection': projection, 'mean': normalizer.mean_, 'scale': normalizer.scale_, 'coef': head.coef_, 'intercept': head.intercept_}
        torch.save({'state_dict': model.state_dict(), 'image_mean': sx.mean_, 'image_scale': sx.scale_, 'target_mean': sy.mean_, 'target_scale': sy.scale_, 'heads': fitted_heads, 'nuisance_singular_values': singular, 'features': FEATURES, 'seed': seed}, out / f'30_overfit_seed{seed}.pt')
        print('Completed overfit/decomposition seed', seed, flush=True)
    pd.DataFrame(rows).to_csv(out / '30_monthly_stress_metrics.csv', index=False)
    pd.DataFrame(history).to_csv(out / '30_training_history.csv', index=False)
    pd.DataFrame(snapshots).to_csv(out / '30_early_late_fit.csv', index=False)
    metrics = pd.DataFrame(rows)
    summary = metrics.groupby(['method', 'seed', 'condition', 'draw'])[['log_mse', 'log_mae', 'prediction_drift_mse']].mean().groupby(['method', 'seed', 'condition']).mean().groupby(['method', 'condition']).agg(log_mse=('log_mse', 'mean'), seed_sd=('log_mse', 'std'), drift_mse=('prediction_drift_mse', 'mean')).reset_index()
    summary.to_csv(out / '30_summary.csv', index=False)
    verification = {'source_dataset_sha256': hashlib.sha256((args.baseline / '27_lake_only_samples.csv').read_bytes()).hexdigest(), 'source_2024_predictions_reproduced': True, 'same_perturbations_every_model': True, 'finite_metrics': bool(np.isfinite(metrics[['log_mse', 'log_mae', 'prediction_drift_mse']]).all().all()), 'all_expected_months_each_condition': bool(metrics.groupby(['method', 'seed', 'condition', 'draw']).month.nunique().eq(5).all()), '2025_and_clear_lake_accessed': False, 'overfit_diagnosis_not_assumed': True, 'training_environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform()}}
    (out / '30_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print(summary.loc[summary.condition.isin(['clean', 'gain_plus10_noise5'])].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
