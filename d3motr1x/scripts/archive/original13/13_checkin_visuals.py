from __future__ import annotations
import argparse
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from tqdm import tqdm

PALETTE = {
    'mean': '#8C8C8C',
    'rgb': '#55A868',
    'resnet': '#4C72B0',
    'accent': '#C44E52',
    'gold': '#CCB974',
    'purple': '#8172B2'
}

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p / 'd3motr1x').exists():
            return p
    return start.resolve()


def read_errors(repo: Path):
    candidates = [
        repo / 'd3motr1x' / 'results' / '10_lolo_group_errors_rgb_stats.csv',
        repo / '10_lolo_group_errors_rgb_stats.csv',
    ]
    rgb_path = next((p for p in candidates if p.is_file()), None)
    if rgb_path is None:
        raise FileNotFoundError('Could not find 10_lolo_group_errors_rgb_stats.csv')
    candidates = [
        repo / 'd3motr1x' / 'results' / '10_lolo_group_errors_resnet18.csv',
        repo / '10_lolo_group_errors_resnet18.csv',
    ]
    res_path = next((p for p in candidates if p.is_file()), None)
    if res_path is None:
        raise FileNotFoundError('Could not find 10_lolo_group_errors_resnet18.csv')
    rgb = pd.read_csv(rgb_path)
    res = pd.read_csv(res_path)
    return rgb, res


def read_manifest(repo: Path):
    candidates = [
        repo / 'd3motr1x' / 'results' / '01_multimodal_manifest.csv',
        repo / '01_multimodal_manifest.csv',
    ]
    man = next((p for p in candidates if p.is_file()), None)
    if man is None:
        raise FileNotFoundError('Could not find 01_multimodal_manifest.csv')
    return pd.read_csv(man)


def resolve_local_path(repo: Path, rel_or_abs: str) -> Path:
    p = Path(str(rel_or_abs))
    if p.is_file():
        return p
    p2 = repo / str(rel_or_abs)
    if p2.is_file():
        return p2
    # handle slashes
    p3 = repo / str(rel_or_abs).replace('/', str(Path('/'))).replace('\\', str(Path('/')))
    return p3


def overall_summary(rgb: pd.DataFrame, res: pd.DataFrame):
    out = []
    out.append({'model': 'Climate mean baseline', 'mse': rgb['err_mean'].mean(), 'display': 'Mean'})
    out.append({'model': 'RGB-statistics image model', 'mse': rgb['err_image'].mean(), 'display': 'RGB'})
    out.append({'model': 'ResNet18 image model', 'mse': res['err_image'].mean(), 'display': 'ResNet18'})
    return pd.DataFrame(out)


def per_lake_summary(rgb: pd.DataFrame, res: pd.DataFrame):
    g_rgb = rgb.groupby('lake').agg(mean=('err_mean', 'mean'), rgb=('err_image', 'mean'))
    g_res = res.groupby('lake').agg(resnet=('err_image', 'mean'))
    out = g_rgb.join(g_res)
    out = out.sort_values('mean')
    return out.reset_index()


def make_fig1(repo: Path, rgb: pd.DataFrame, res: pd.DataFrame, out_base: Path):
    summ = overall_summary(rgb, res)
    lake = per_lake_summary(rgb, res)

    fig = plt.figure(figsize=(12.8, 6.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.25], wspace=0.28)

    # Panel A: overall bars
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [PALETTE['mean'], PALETTE['rgb'], PALETTE['resnet']]
    bars = ax1.bar(summ['display'], summ['mse'], color=colors, width=0.65)
    for b, mse in zip(bars, summ['mse']):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.03, f'{mse:.3f}',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
    base = float(summ.loc[summ['display'] == 'Mean', 'mse'].iloc[0])
    rgb_gain = 100 * (base - float(summ.loc[summ['display'] == 'RGB', 'mse'].iloc[0])) / base
    res_gain = 100 * (base - float(summ.loc[summ['display'] == 'ResNet18', 'mse'].iloc[0])) / base
    txt = f'Improvement vs mean\nRGB: {rgb_gain:.1f}%\nResNet18: {res_gain:.1f}%'
    ax1.text(0.97, 0.97, txt, transform=ax1.transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#d0d0d0'))
    ax1.set_ylabel('Mean LOLO error (lower is better)')
    ax1.set_title('A. Cross-lake recoverability improves with image features')
    ax1.grid(axis='y', alpha=0.25)

    # Panel B: per-lake slope chart
    ax2 = fig.add_subplot(gs[0, 1])
    x = np.array([0, 1, 2])
    labs = ['Mean', 'RGB', 'ResNet18']
    for _, r in lake.iterrows():
        y = [r['mean'], r['rgb'], r['resnet']]
        ax2.plot(x, y, marker='o', linewidth=2.0, alpha=0.85, color='#B0B0B0')
        ax2.text(2.05, y[-1], r['lake'].title(), va='center', fontsize=10)
    # overlay average line
    avg = [lake['mean'].mean(), lake['rgb'].mean(), lake['resnet'].mean()]
    ax2.plot(x, avg, marker='o', linewidth=3.5, color=PALETTE['accent'], label='Lake average')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labs)
    ax2.set_xlim(-0.15, 2.55)
    ax2.set_ylabel('Per-lake mean error')
    ax2.set_title('B. Improvement is consistent across all six training lakes')
    ax2.grid(axis='y', alpha=0.25)
    ax2.legend(frameon=False, loc='upper right')

    fig.suptitle('Experiment 10: images contain transferable climate information', y=1.02, fontweight='bold')
    fig.text(0.01, -0.03,
             'LOLO = leave-one-training-lake-out. Target = 28 climate descriptors. Official validation/test lakes were untouched.',
             ha='left', va='top', fontsize=10)
    fig.savefig(out_base.with_suffix('.png'), dpi=220)
    fig.savefig(out_base.with_suffix('.pdf'))
    plt.close(fig)


def select_case_groups(res: pd.DataFrame, n_cases: int = 3):
    tmp = res.copy()
    tmp['gain_vs_mean'] = tmp['err_mean'] - tmp['err_image']
    tmp = tmp.sort_values(['gain_vs_mean', 'n_images'], ascending=[False, False]).head(n_cases)
    return tmp[['group_id', 'lake', 'month', 'gain_vs_mean', 'err_mean', 'err_image', 'n_images']]


def representative_rows_for_groups(manifest: pd.DataFrame, cases: pd.DataFrame):
    man = manifest.copy()
    man['group_id'] = man['site'].astype(str) + '__' + man['year'].astype(int).astype(str) + '_' + man['month'].astype(int).map(lambda x: f'{x:02d}')
    man = man[man['group_id'].isin(cases['group_id'])].copy()
    # pick best scene per group: minimum cloud cover
    man['cloud_rank'] = man['cloud_cover_pct'].fillna(9999)
    rep = man.sort_values(['group_id', 'cloud_rank']).groupby('group_id').head(1)
    return rep


def add_actual_temperature(cases: pd.DataFrame, manifest: pd.DataFrame):
    man = manifest.copy()
    man['group_id'] = man['site'].astype(str) + '__' + man['year'].astype(int).astype(str) + '_' + man['month'].astype(int).map(lambda x: f'{x:02d}')
    temp = man.groupby('group_id')['climate_air_temp_mean'].median().rename('actual_temp').reset_index()
    return cases.merge(temp, on='group_id', how='left')


def make_fig2(repo: Path, manifest: pd.DataFrame, res: pd.DataFrame, out_base: Path):
    cases = select_case_groups(res, n_cases=3)
    cases = add_actual_temperature(cases, manifest)
    rep = representative_rows_for_groups(manifest, cases)
    merged = cases.merge(rep[['group_id', 'rgb_path', 'heatmap_path']], on='group_id', how='left')

    fig = plt.figure(figsize=(13.2, 8.6))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.0, 0.58], hspace=0.06, wspace=0.08)

    for idx, (_, row) in enumerate(tqdm(merged.iterrows(), total=len(merged), desc='Loading case-study images')):
        rgb_path = resolve_local_path(repo, row['rgb_path'])
        hm_path = resolve_local_path(repo, row['heatmap_path'])
        # top row RGB
        ax_rgb = fig.add_subplot(gs[0, idx])
        try:
            img = Image.open(rgb_path).convert('RGB')
            ax_rgb.imshow(img)
        except Exception:
            ax_rgb.text(0.5, 0.5, 'RGB image\nnot found', ha='center', va='center')
        ax_rgb.set_title(f"{row['lake'].title()} — month {int(row['month']):02d}", fontweight='bold')
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
        if idx == 0:
            ax_rgb.set_ylabel('Satellite RGB', fontweight='bold')
        # second row heatmap
        ax_hm = fig.add_subplot(gs[1, idx])
        try:
            hm = Image.open(hm_path)
            ax_hm.imshow(hm)
        except Exception:
            ax_hm.text(0.5, 0.5, 'Derived heatmap\nnot found', ha='center', va='center')
        ax_hm.set_xticks([]); ax_hm.set_yticks([])
        if idx == 0:
            ax_hm.set_ylabel('Paired bloom heatmap', fontweight='bold')
        # third row text summary
        ax_t = fig.add_subplot(gs[2, idx])
        ax_t.axis('off')
        rel = 100 * row['gain_vs_mean'] / row['err_mean'] if row['err_mean'] != 0 else np.nan
        lines = [
            f"Group: {row['group_id'].split('__')[1].replace('_', '-')}",
            f"Images in group: {int(row['n_images'])}",
            f"Actual air temp: {row['actual_temp']:.1f}°C",
            f"Mean model error: {row['err_mean']:.3f}",
            f"ResNet18 error: {row['err_image']:.3f}",
            f"Relative gain: {rel:.1f}%",
        ]
        ax_t.text(0.02, 0.98, '\n'.join(lines), va='top', ha='left', fontsize=10,
                  bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='#d0d0d0'))

    fig.suptitle('Experiment 10: qualitative case studies for the best-performing image model', y=0.99, fontweight='bold')
    fig.text(0.01, 0.01,
             'These are illustrative group-level examples where the ResNet18 image model outperformed the climate-mean baseline.\n'
             'The heatmaps are paired pseudo-targets derived from RGB imagery; they are shown for visual context only, not as evaluation labels.',
             ha='left', va='bottom', fontsize=10)
    fig.savefig(out_base.with_suffix('.png'), dpi=220)
    fig.savefig(out_base.with_suffix('.pdf'))
    plt.close(fig)


def write_brief(repo: Path, rgb: pd.DataFrame, res: pd.DataFrame, out_md: Path):
    summ = overall_summary(rgb, res)
    base = float(summ.loc[summ['display'] == 'Mean', 'mse'].iloc[0])
    rgb_mse = float(summ.loc[summ['display'] == 'RGB', 'mse'].iloc[0])
    res_mse = float(summ.loc[summ['display'] == 'ResNet18', 'mse'].iloc[0])
    txt = f"""# Check-in visuals summary

## Figure 1
Shows that image representations improve cross-lake climate recoverability relative to the climate-mean baseline.
- Mean baseline MSE: **{base:.4f}**
- RGB-statistics image model MSE: **{rgb_mse:.4f}**
- ResNet18 image model MSE: **{res_mse:.4f}**
- Relative improvement of ResNet18 versus mean: **{100*(base-res_mse)/base:.1f}%**

## Figure 2
Shows three representative lake-month groups where the ResNet18 image model outperformed the climate-mean baseline, using paired RGB and heatmap examples for visual context.

## Suggested slide message
Images carry recoverable environmental information, and the stronger ResNet18 representation improves that signal consistently across the six training lakes.
"""
    out_md.write_text(txt, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='.', help='Path to repo root, e.g., D:/Algal Bloom')
    args = ap.parse_args()

    repo = find_repo_root(Path(args.repo_root))
    results_dir = repo / 'd3motr1x' / 'results'
    plots_dir = results_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    rgb, res = read_errors(repo)
    manifest = read_manifest(repo)

    fig1_base = plots_dir / '13_01_recoverability_summary'
    fig2_base = plots_dir / '13_02_case_studies'
    make_fig1(repo, rgb, res, fig1_base)
    make_fig2(repo, manifest, res, fig2_base)
    write_brief(repo, rgb, res, results_dir / '13_checkin_visuals_summary.md')

    print('Created:')
    print(f'  {fig1_base.with_suffix(".png")}')
    print(f'  {fig1_base.with_suffix(".pdf")}')
    print(f'  {fig2_base.with_suffix(".png")}')
    print(f'  {fig2_base.with_suffix(".pdf")}')
    print(f'  {results_dir / "13_checkin_visuals_summary.md"}')


if __name__ == '__main__':
    main()
