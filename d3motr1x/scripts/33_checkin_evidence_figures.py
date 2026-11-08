import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'scripts' else Path('D:/Algal Bloom/d3motr1x')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=PROJECT / 'results/33_checkin_update')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    baseline = PROJECT / 'results/27_taihu_baseline'
    saved = pd.read_csv(baseline / '28_predictions_2024.csv')
    monthly = saved.assign(error=(saved.prediction_log_chl - saved.log_chl) ** 2).groupby(['method', 'seed', 'month']).error.mean()
    scores = monthly.groupby(['method', 'seed']).mean()
    summary = scores.groupby('method').mean()
    expected = pd.read_csv(baseline / '28_summary.csv').set_index('method').log_mse
    assert np.allclose(summary.sort_index(), expected.sort_index())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})

    def save(fig, name):
        fig.savefig(out / (name + '.png'), dpi=220, facecolor='white')
        fig.savefig(out / (name + '.pdf'), facecolor='white')
        plt.close(fig)

    names = {'Spectral_ridge': 'Spectral ridge', 'D_curriculum': 'Curriculum student', 'C_reliable_distillation': 'Reliable distillation', 'A_supervised': 'Supervised student', 'B_shared_private': 'Shared/private student', 'Image_climate_teacher': 'Image + climate teacher', 'Training_mean': 'Training mean'}
    colors = {'Spectral_ridge': '#24415c', 'D_curriculum': '#007f78', 'C_reliable_distillation': '#55a9a5', 'A_supervised': '#7895ae', 'B_shared_private': '#b292b5'}
    methods = sorted(names, key=lambda m: summary[m])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [1.4, 1]})
    fig.subplots_adjust(left=.195, right=.98, bottom=.18, top=.88, wspace=.4)
    for i, method in enumerate(methods):
        value = summary[method]
        ax.barh(i, value, color=colors.get(method, '#ced6de'), height=.62)
        ax.text(value + .0006, i, f'{value:.4f}', va='center', fontsize=14)
    ax.set_yticks(range(len(methods)), [names[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, .044)
    ax.set_xlabel('Equal-month log₁₀ MSE · lower is better')
    ax.set_title('Spectral ridge remains strongest', loc='left', fontsize=18, weight='bold', pad=20)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    paired = scores.unstack('method').loc[[11, 22, 33, 44, 55]]
    for i, seed in enumerate(paired.index):
        ys = [paired.loc[seed, 'A_supervised'], paired.loc[seed, 'D_curriculum']]
        bx.plot([0, 1], ys, color='#9eaeb7', lw=1.7)
        bx.scatter([0, 1], ys, c=[colors['A_supervised'], colors['D_curriculum']], s=65, zorder=3)
    bx.axhline(summary.Spectral_ridge, color=colors['Spectral_ridge'], ls='--', label='Spectral ridge')
    bx.set_xticks([0, 1], ['Supervised', 'Curriculum'])
    bx.set_xlim(-.15, 1.35)
    bx.set_ylim(.0215, .028)
    bx.set_ylabel('Equal-month log₁₀ MSE')
    bx.set_title('Improvement in 4 of 5 seeds', loc='left', fontsize=18, weight='bold', pad=20)
    bx.legend(frameon=False, fontsize=13, loc='upper right')
    bx.grid(axis='y', alpha=.15)
    save(fig, '33_01_comparison')
    context = np.load(baseline / '27_water_rgb_context.npz')
    rgb, water = context['rgb'].copy(), context['water']
    rgb[~water] = [1, 1, 1]
    west, east, south, north = context['extent']
    h, w = water.shape
    lon, lat = np.meshgrid(np.linspace(west, east, w, endpoint=False) + (east - west) / w / 2, np.linspace(north, south, h, endpoint=False) - (north - south) / h / 2)
    cx, cy = np.floor(lon / .01).astype(int), np.floor(lat / .01).astype(int)
    aug = saved.loc[saved.month.eq('2024-08')]

    def raster(frame, column):
        lookup = {(int(r.cx), int(r.cy)): getattr(r, column) for r in frame.itertuples()}
        values = np.array([lookup.get((x, y), np.nan) for x, y in zip(cx.ravel(), cy.ravel())]).reshape(h, w)
        return np.where(water, values, np.nan)

    ref = aug.loc[aug.method.eq('A_supervised') & aug.seed.eq(11), ['cx', 'cy', 'chl_reference']]
    panels = [rgb, raster(ref, 'chl_reference')]
    for method in ['A_supervised', 'D_curriculum']:
        frame = aug.loc[aug.method.eq(method)].assign(predicted=lambda t: 10 ** t.prediction_log_chl).groupby(['cx', 'cy']).predicted.mean().reset_index()
        panels.append(raster(frame, 'predicted'))
    fig, axes = plt.subplots(1, 4, figsize=(16, 6))
    fig.subplots_adjust(left=.015, right=.93, top=.9, bottom=.09, wspace=.08)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#f0f2f4')
    for i, (ax, panel, title) in enumerate(zip(axes, panels, ['Water-only S2 RGB', 'Satellite reference', 'Supervised student', 'Curriculum student'])):
        if i == 0:
            ax.imshow(panel, extent=[west, east, south, north])
        else:
            rgba = cmap(plt.Normalize(0, 35)(np.ma.masked_invalid(panel)))
            rgba[~water] = [1, 1, 1, 1]
            ax.imshow(rgba, extent=[west, east, south, north])
        ax.set_title(title, fontsize=15, weight='bold', pad=17)
        ax.set_aspect(1 / np.cos(np.deg2rad(31.2)))
        ax.axis('off')
    cb = fig.add_axes([.947, .23, .012, .5])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 35), cmap=cmap), cax=cb, label='Chlorophyll-a (µg/L)', ticks=[0, 10, 20, 30, 35], extend='max')
    save(fig, '33_02_maps')
    stress = pd.read_csv(PROJECT / 'results/30_robustness/30_summary.csv').set_index(['method', 'condition'])
    changes = [100 * (stress.loc[('Overfit_nuisance_removed', condition), 'log_mse'] / stress.loc[('Overfit_full_latent_ridge', condition), 'log_mse'] - 1) for condition in ['clean', 'gain_plus10_noise5']]
    changes.append(100 * (stress.loc[('Overfit_nuisance_removed', 'gain_plus10_noise5'), 'drift_mse'] / stress.loc[('Overfit_full_latent_ridge', 'gain_plus10_noise5'), 'drift_mse'] - 1))
    fig, ax = plt.subplots(figsize=(16, 5.8))
    fig.subplots_adjust(left=.28, right=.94, top=.88, bottom=.2)
    ax.barh(range(3), changes, color=['#007f78', '#b96345', '#007f78'], height=.55)
    ax.axvline(0, color='#43566a', lw=1)
    ax.set_yticks(range(3), ['Clean prediction error', 'Combined-stress error', 'Prediction drift under stress'])
    ax.invert_yaxis()
    ax.set_xlim(-48, 16)
    for i, value in enumerate(changes):
        ax.text(value - 1 if value < 0 else value + 1, i, f'{value:+.1f}%', va='center', ha='right' if value < 0 else 'left', fontsize=21, weight='bold')
    ax.set_xlabel('Change after removing nuisance directions (%) · negative means lower', labelpad=17)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    save(fig, '33_03_decomposition')
    evidence = {'ridge_gain_vs_mean_pct': float(100 * (1 - summary.Spectral_ridge / summary.Training_mean)), 'curriculum_gain_vs_supervised_pct': float(100 * (1 - summary.D_curriculum / summary.A_supervised)), 'stress_changes_pct': changes, 'baseline_scores_recomputed_from_predictions': True, 'map_date_fixed': '2024-08', 'map_semantics': 'Satellite-reference estimates; not field HAB masks'}
    (out / '33_evidence_verification.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
