from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

# seaborn-deep-like palette requested by user
COLORS = {
    'blue': '#4C72B0',
    'orange': '#DD8452',
    'green': '#55A868',
    'red': '#C44E52',
    'purple': '#8172B2',
    'brown': '#937860',
    'pink': '#DA8BC3',
    'gray': '#8C8C8C',
    'yellow': '#CCB974',
    'cyan': '#64B5CD',
}


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def load_data(repo: Path, encoder: str):
    results = repo / 'd3motr1x' / 'results'
    tag = encoder.replace('-', '_')
    pred_path = results / f'06_monthly_temp_predictions_{tag}.csv'
    code_path = results / f'06_shared_private_codes_{tag}.npz'
    if not pred_path.is_file():
        alt = repo / f'06_monthly_temp_predictions_{tag}.csv'
        if alt.is_file():
            pred_path = alt
            results = repo
    if not code_path.is_file():
        alt = repo / f'06_shared_private_codes_{tag}.npz'
        if alt.is_file():
            code_path = alt
            results = repo
    if not pred_path.is_file():
        raise FileNotFoundError(f'{pred_path} missing. Run Script 06 first.')
    if not code_path.is_file():
        raise FileNotFoundError(f'{code_path} missing. Run Script 06 first.')

    pred = pd.read_csv(pred_path)
    z = np.load(code_path, allow_pickle=True)
    code_df = pd.DataFrame({'group_id': z['group_id'], 'split': z['split']})
    for i in range(z['shared'].shape[1]):
        code_df[f'sh{i+1}'] = z['shared'][:, i]
    for i in range(z['private'].shape[1]):
        code_df[f'pr{i+1}'] = z['private'][:, i]
    for i in range(z['image_pca'].shape[1]):
        code_df[f'im{i+1}'] = z['image_pca'][:, i]
    return pred, code_df, results


def add_discordance_scores(code_df: pd.DataFrame):
    tr = code_df[code_df['split'] == 'train'].copy()
    va = code_df[code_df['split'] == 'validation'].copy()

    def score(prefix: str, out_name: str):
        train_cols = [c for c in code_df.columns if c.startswith(prefix)]
        A = tr[train_cols].to_numpy(dtype=float)
        B = va[train_cols].to_numpy(dtype=float)
        D = cdist(B, A)
        va[out_name] = np.sort(D, axis=1)[:, :5].mean(axis=1)

    score('im', 'image_discordance')
    score('sh', 'shared_discordance')
    score('pr', 'private_discordance')
    return va[['group_id', 'split', 'image_discordance', 'shared_discordance', 'private_discordance']]


def build_curve(df: pd.DataFrame, score_col: str, model_col: str, baseline_col: str, y_col: str):
    x = df.sort_values(score_col).reset_index(drop=True).copy()
    rows = []
    for k in range(0, len(x) + 1):
        pred = x[baseline_col].copy()
        if k > 0:
            pred.iloc[:k] = x.loc[:k-1, model_col].to_numpy()
        rows.append({
            'selected_groups': k,
            'coverage': k / len(x),
            'mse': mse(x[y_col], pred),
        })
    return x, pd.DataFrame(rows)


def plot_curve(curve: pd.DataFrame, baseline_mse: float, out: Path, title: str):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(curve['coverage'] * 100, curve['mse'], marker='o', linewidth=2.2,
            color=COLORS['blue'], label='Gated private prediction')
    ax.axhline(baseline_mse, linestyle='--', linewidth=2,
               color=COLORS['orange'], label='Climatology baseline')
    best = curve.loc[curve['mse'].idxmin()]
    ax.scatter([best['coverage'] * 100], [best['mse']], s=85, color=COLORS['red'], zorder=5)
    ax.annotate(f"best = {best['mse']:.3f}\ncoverage = {best['coverage']*100:.1f}%",
                (best['coverage'] * 100, best['mse']), xytext=(8, -28),
                textcoords='offset points', fontsize=10)
    ax.set_xlabel('Coverage: groups using image-based private prediction (%)')
    ax.set_ylabel('Validation MSE for monthly mean air temperature')
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, out: Path, score_col: str, title: str):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    err = (df['image_private_residual_air_temp_pred'] - df['actual_air_temp_mean']).abs()
    ax.scatter(df[score_col], err, s=75, color=COLORS['purple'], alpha=0.85)
    for _, r in df.nsmallest(3, score_col).iterrows():
        ax.scatter(r[score_col], abs(r['image_private_residual_air_temp_pred'] - r['actual_air_temp_mean']),
                   s=95, color=COLORS['green'], zorder=5)
        ax.annotate(r['group_id'].split('__')[1],
                    (r[score_col], abs(r['image_private_residual_air_temp_pred'] - r['actual_air_temp_mean'])),
                    xytext=(5, 4), textcoords='offset points', fontsize=9)
    ax.set_xlabel('Image-space discordance score (lower = closer to train lakes)')
    ax.set_ylabel('Absolute error of private prediction (°C)')
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_predictions(df_sorted: pd.DataFrame, gated_pred: pd.Series, out: Path, title: str):
    labels = [g.split('__')[1].replace('_', '-') for g in df_sorted['group_id']]
    x = np.arange(len(df_sorted))
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(x, df_sorted['actual_air_temp_mean'], marker='o', linewidth=2.2, color=COLORS['green'], label='Actual')
    ax.plot(x, df_sorted['climatology_air_temp_pred'], marker='o', linewidth=1.8, color=COLORS['orange'], label='Climatology')
    ax.plot(x, gated_pred, marker='o', linewidth=2.0, color=COLORS['blue'], label='Gated prediction')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Monthly mean air temperature (°C)')
    ax.set_xlabel('Validation lake-month groups (sorted by discordance)')
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def write_report(out_md: Path, encoder: str, full_mse: float, shared_mse: float,
                 private_mse: float, clim_mse: float, best_k: int, best_cov: float,
                 best_mse: float, score_name: str, selected_groups: list[str]):
    improvement = clim_mse - best_mse
    lines = [
        f'# Experiment 07 — Selective discordance proof-of-concept ({encoder})',
        '',
        '## Question',
        'Can a simple discordance score identify validation groups where an image-based climate bridge should be trusted, with fallback to climatology elsewhere?',
        '',
        '## Setup',
        '- Target: monthly **air temperature mean** only (single-variable proof of concept, not full climate reconstruction).',
        '- Image model used for gating: **image_private_residual_air_temp_pred** from Script 06.',
        f'- Discordance score: **{score_name}**, computed as the mean 5-nearest-neighbour distance from each validation group to the training groups.',
        '- Strategy: sort validation groups by discordance; use image-based prediction for the lowest-discordance groups and climatology for the rest.',
        '',
        '## Ungated validation MSE',
        f'- Climatology baseline: **{clim_mse:.4f}**',
        f'- Full image bridge: **{full_mse:.4f}**',
        f'- Shared CCA bridge: **{shared_mse:.4f}**',
        f'- Private residual bridge: **{private_mse:.4f}**',
        '',
        '## Best selective result (exploratory)',
        f'- Best number of selected validation groups: **{best_k} / 18**',
        f'- Coverage: **{best_cov*100:.1f}%**',
        f'- Gated validation MSE: **{best_mse:.4f}**',
        f'- Improvement over climatology: **{improvement:.4f}**',
        '',
        '## Selected low-discordance groups',
    ]
    for g in selected_groups:
        lines.append(f'- {g}')
    lines += [
        '',
        '## Interpretation',
        '- This is a **proof-of-concept diagnostic**, not a locked final evaluation.',
        '- It shows that image-based predictions can be useful on a subset of low-discordance groups if we know when to trust them.',
        '- It does **not** prove that the current bridge beats climatology globally, or that discordance-aware distillation already works.',
        '- The result motivates the next step: learn or calibrate the gate using only training data, then test it prospectively on unseen lakes.',
    ]
    out_md.write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', default='rgb-stats', choices=['rgb-stats', 'resnet18'],
                    help='Use outputs produced by Scripts 05 and 06.')
    ap.add_argument('--score', default='image_discordance',
                    choices=['image_discordance', 'shared_discordance', 'private_discordance'],
                    help='Discordance score used to rank validation groups.')
    args = ap.parse_args()
    tag = args.encoder.replace('-', '_')

    repo = Path(__file__).resolve().parents[2]
    pred, code_df, results = load_data(repo, args.encoder)
    score_df = add_discordance_scores(code_df)

    val = pred[pred['split'] == 'validation'].copy()
    val = val.merge(score_df, on=['group_id', 'split'], how='left')

    y_col = 'actual_air_temp_mean'
    baseline_col = 'climatology_air_temp_pred'
    model_col = 'image_private_residual_air_temp_pred'

    full_mse = mse(val[y_col], val['full_image_air_temp_pred'])
    shared_mse = mse(val[y_col], val['cca_shared_air_temp_pred'])
    private_mse = mse(val[y_col], val['image_private_residual_air_temp_pred'])
    clim_mse = mse(val[y_col], val['climatology_air_temp_pred'])

    val_sorted, curve = build_curve(val, args.score, model_col, baseline_col, y_col)
    best = curve.loc[curve['mse'].idxmin()]
    best_k = int(best['selected_groups'])
    best_cov = float(best['coverage'])
    best_mse = float(best['mse'])

    gated_pred = val_sorted[baseline_col].copy()
    if best_k > 0:
        gated_pred.iloc[:best_k] = val_sorted.loc[:best_k-1, model_col].to_numpy()
    selected = val_sorted.head(best_k)['group_id'].tolist()

    plots = results / 'plots'
    plots.mkdir(parents=True, exist_ok=True)
    plot_curve(curve, clim_mse, plots / f'07_selective_mse_curve_{tag}.png',
               f'Selective proof of concept ({args.encoder})')
    plot_scatter(val_sorted, plots / f'07_discordance_vs_error_{tag}.png', args.score,
                 f'Discordance vs private-model error ({args.encoder})')
    plot_predictions(val_sorted, gated_pred, plots / f'07_gated_predictions_{tag}.png',
                     f'Actual vs gated air-temperature predictions ({args.encoder})')

    write_report(results / f'07_selective_discordance_poc_{tag}.md',
                 args.encoder, full_mse, shared_mse, private_mse, clim_mse,
                 best_k, best_cov, best_mse, args.score, selected)

    print(f'Encoder: {args.encoder}')
    print(f'Validation climatology MSE: {clim_mse:.4f}')
    print(f'Validation private-only MSE: {private_mse:.4f}')
    print(f'Best gated MSE ({args.score}): {best_mse:.4f}')
    print(f'Best coverage: {best_k}/18 groups = {best_cov*100:.1f}%')
    print('Plots:')
    print(f'  {plots / f"07_selective_mse_curve_{tag}.png"}')
    print(f'  {plots / f"07_discordance_vs_error_{tag}.png"}')
    print(f'  {plots / f"07_gated_predictions_{tag}.png"}')
    print(f'Report: {results / f"07_selective_discordance_poc_{tag}.md"}')


if __name__ == '__main__':
    main()
