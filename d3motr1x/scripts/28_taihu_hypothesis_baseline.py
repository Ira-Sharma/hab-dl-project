import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn


FEATURES = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'NDCI']
SEEDS = [11, 22, 33, 44, 55]
METHODS = ['A_supervised', 'B_shared_private', 'C_reliable_distillation', 'D_curriculum']


class Student(nn.Module):
    def __init__(self, nx, nc):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(nx, 32), nn.Tanh(), nn.Linear(32, 16))
        self.climate = nn.Sequential(nn.Linear(nc, 32), nn.Tanh(), nn.Linear(32, 16))
        self.predict = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
        self.image_decode = nn.Linear(16, nx)
        self.climate_decode = nn.Linear(16, nc)

    def forward(self, x):
        return self.predict(self.image(x)).squeeze(-1)


def balanced_weights(months):
    sizes = pd.Series(months).value_counts()
    w = np.array([1 / sizes[m] for m in months])
    return w / w.mean()


def fit_ridge(x, y, months, test, alpha=10):
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=alpha).fit(scaler.transform(x), y, sample_weight=balanced_weights(months))
    return model.predict(scaler.transform(test))


def covariance_penalty(z):
    shared, private = z[:, :8], z[:, 8:]
    shared = shared - shared.mean(0)
    private = private - private.mean(0)
    return ((shared.T @ private / len(z)) ** 2).mean()


def train_student(x, c, y, w, teacher, reliability, order, test, seed, method, steps):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = Student(x.shape[1], c.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    tensors = [torch.tensor(a, dtype=torch.float32) for a in [x, c, y, w, teacher, reliability]]
    xt, ct, yt, wt, tt, rt = tensors
    rng = np.random.default_rng(seed)
    n = len(x)
    for step in range(steps):
        pool = order[:max(1, int(n * ([1 / 3, 2 / 3, 1][min(2, 3 * step // steps)])))] if method == 3 else np.arange(n)
        sampling = w[pool] / w[pool].sum()
        idx = rng.choice(pool, size=256, replace=True, p=sampling)
        z = model.image(xt[idx])
        prediction = model.predict(z).squeeze(-1)
        loss = ((prediction - yt[idx]) ** 2).mean()
        if method >= 1:
            zc = model.climate(ct[idx])
            recon = ((model.image_decode(z) - xt[idx]) ** 2).mean() + ((model.climate_decode(zc) - ct[idx]) ** 2).mean()
            align = ((z[:, :8] - zc[:, :8]) ** 2).mean()
            loss = loss + .05 * recon + .05 * align + .01 * (covariance_penalty(z) + covariance_penalty(zc))
        if method >= 2:
            loss = loss + .25 * (rt[idx] * (prediction - tt[idx]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(test, dtype=torch.float32)).numpy()
    return pred, model.state_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'results/27_taihu_baseline')
    parser.add_argument('--steps', type=int, default=600)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.output
    d = pd.read_csv(out / '27_lake_only_samples.csv')
    climate = [c for c in d if c.startswith('climate_')]
    train = d.split.eq('train').to_numpy()
    evaluate = d.split.eq('evaluation').to_numpy()
    assert set(d.loc[train, 'month'].str[:4]) == {'2021', '2022', '2023'}
    assert set(d.loc[evaluate, 'month'].str[:4]) == {'2024'}
    assert not d.month.str.startswith('2025').any()
    config = {'seeds': SEEDS, 'steps_each': args.steps, 'batch_size': 256, 'learning_rate': .001, 'weight_decay': .001, 'ridge_alpha': 10, 'reconstruction_weight': .05, 'alignment_weight': .05, 'orthogonality_weight': .01, 'distillation_weight': .25, 'distillation_teacher': 'Ridge on image+ERA5; full-training teacher targets; leave-year-out training residuals determine confidence', 'curriculum': 'Rank by cross-fitted teacher confidence times normalized image coverage and reference date support; first third, then two thirds, then all; equal updates', 'inference': 'S2 features only for all neural students', 'model_selection': 'None; all methods reported; 2024 never used for training or early stopping', 'field_ground_truth': False, 'forecast': False}
    (out / '28_training_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    x, c, y = d[FEATURES].to_numpy(), d[climate].to_numpy(), d.log_chl.to_numpy()
    months = d.month.to_numpy()
    w = balanced_weights(months[train])
    sx, sc, sy = [StandardScaler().fit(a[train]) for a in [x, c, y[:, None]]]
    xs, cs, ys = sx.transform(x), sc.transform(c), sy.transform(y[:, None]).ravel()
    fusion = np.column_stack([x, c])
    teacher_train = fit_ridge(fusion[train], y[train], months[train], fusion[train])
    teacher_eval = fit_ridge(fusion[train], y[train], months[train], fusion[evaluate])
    oof = np.full(train.sum(), np.nan)
    years = d.loc[train, 'month'].str[:4].to_numpy()
    for year in sorted(set(years)):
        inner_train, inner_eval = years != year, years == year
        oof[inner_eval] = fit_ridge(fusion[train][inner_train], y[train][inner_train], months[train][inner_train], fusion[train][inner_eval])
    errors = np.abs(oof - y[train])
    reliability = np.clip(np.exp(-errors / max(np.median(errors), .01)), .05, 1)
    quality = np.minimum(d.loc[train, 'image_coverage'].to_numpy(), 1) * np.minimum(d.loc[train, 'reference_dates'].to_numpy() / 4, 1)
    order = np.argsort(-(reliability * quality), kind='stable')
    confidence = d.loc[train, ['month', 'cx', 'cy']].copy()
    confidence['teacher_oof_log_chl'] = oof
    confidence['teacher_oof_abs_error'] = errors
    confidence['distillation_weight'] = reliability
    confidence['curriculum_score'] = reliability * quality
    confidence.to_csv(out / '28_training_confidence.csv', index=False)
    base = d.loc[evaluate, ['month', 'cx', 'cy', 'longitude', 'latitude', 'chl_reference', 'log_chl']].reset_index(drop=True)
    records = []

    def save_prediction(name, seed, pred):
        frame = base.copy()
        frame['method'], frame['seed'], frame['prediction_log_chl'] = name, seed, pred
        records.append(frame)

    save_prediction('Training_mean', 0, np.full(evaluate.sum(), np.average(y[train], weights=w)))
    calendar = pd.Series(y[train]).groupby(pd.Series(months[train]).str[-2:]).mean()
    save_prediction('Seasonal_mean', 0, np.array([calendar[m[-2:]] for m in months[evaluate]]))
    month_number = pd.to_datetime(d.month).dt.month.to_numpy()
    seasonal = np.column_stack([np.sin(2 * np.pi * month_number / 12), np.cos(2 * np.pi * month_number / 12), d.longitude, d.latitude])
    for name, features in [('Location_season_ridge', seasonal), ('Climate_only_ridge', c), ('NDCI_ridge', x[:, [-1]]), ('Spectral_ridge', x)]:
        save_prediction(name, 0, fit_ridge(features[train], y[train], months[train], features[evaluate]))
    save_prediction('Image_climate_teacher', 0, teacher_eval)
    for seed in SEEDS:
        for method, name in enumerate(METHODS):
            pred, state = train_student(xs[train], cs[train], ys[train], w, (teacher_train - sy.mean_[0]) / sy.scale_[0], reliability, order, xs[evaluate], seed, method, args.steps)
            save_prediction(name, seed, pred * sy.scale_[0] + sy.mean_[0])
            torch.save({'state_dict': state, 'features': FEATURES, 'climate_columns': climate, 'image_mean': sx.mean_, 'image_scale': sx.scale_, 'climate_mean': sc.mean_, 'climate_scale': sc.scale_, 'target_mean': sy.mean_, 'target_scale': sy.scale_, 'seed': seed, 'method': name}, out / f'28_{name}_seed{seed}.pt')
            print(seed, name, 'completed', flush=True)
    predictions = pd.concat(records, ignore_index=True)
    assert np.isfinite(predictions.prediction_log_chl).all()
    assert predictions.groupby(['method', 'seed']).size().eq(evaluate.sum()).all()
    predictions.to_csv(out / '28_predictions_2024.csv', index=False)
    predictions['squared_log_error'] = (predictions.prediction_log_chl - predictions.log_chl) ** 2
    predictions['absolute_log_error'] = np.abs(predictions.prediction_log_chl - predictions.log_chl)
    predictions['absolute_ug_error'] = np.abs(10 ** predictions.prediction_log_chl - predictions.chl_reference)
    monthly = predictions.groupby(['method', 'seed', 'month'])[['squared_log_error', 'absolute_log_error', 'absolute_ug_error']].mean().reset_index()
    monthly.to_csv(out / '28_monthly_metrics.csv', index=False)
    scores = monthly.groupby(['method', 'seed'])[['squared_log_error', 'absolute_log_error', 'absolute_ug_error']].mean().reset_index()
    scores.to_csv(out / '28_seed_metrics.csv', index=False)
    summary = scores.groupby('method').agg(log_mse=('squared_log_error', 'mean'), seed_sd=('squared_log_error', 'std'), log_mae=('absolute_log_error', 'mean'), ug_mae=('absolute_ug_error', 'mean')).sort_values('log_mse')
    summary.to_csv(out / '28_summary.csv')
    paired = monthly.loc[monthly.method.isin(METHODS)].pivot(index=['seed', 'month'], columns='method', values='squared_log_error')
    paired.to_csv(out / '28_paired_month_errors.csv')
    print(summary.round(5).to_string())


if __name__ == '__main__':
    main()
