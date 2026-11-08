import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {'Training_mean': 'Training mean', 'Seasonal_mean': 'Seasonal mean', 'Location_season_ridge': 'Location + season', 'Climate_only_ridge': 'Climate only', 'NDCI_ridge': 'NDCI ridge', 'Spectral_ridge': 'Spectral ridge', 'Image_climate_teacher': 'Image + climate teacher', 'A_supervised': 'Supervised student', 'B_shared_private': 'Shared/private student', 'C_reliable_distillation': 'Reliable distillation', 'D_curriculum': 'Curriculum student'}
COLORS = {'Spectral_ridge': '#24415c', 'A_supervised': '#7895ae', 'B_shared_private': '#b292b5', 'C_reliable_distillation': '#55a9a5', 'D_curriculum': '#007f78'}


def save(fig, out, name):
    fig.savefig(out / (name + '.png'), dpi=300, facecolor='white')
    fig.savefig(out / (name + '.pdf'), facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'results/27_taihu_baseline')
    args = parser.parse_args()
    out = args.output
    s = pd.read_csv(out / '28_summary.csv').set_index('method')
    metrics = pd.read_csv(out / '28_seed_metrics.csv')
    monthly = pd.read_csv(out / '28_monthly_metrics.csv')
    p = pd.read_csv(out / '28_predictions_2024.csv')
    d = pd.read_csv(out / '27_lake_only_samples.csv')
    a = monthly.query("method == 'A_supervised'").groupby('month').squared_log_error.mean()
    b = monthly.query("method == 'D_curriculum'").groupby('month').squared_log_error.mean()
    rng = np.random.default_rng(81)
    idx = rng.integers(0, len(a), (20000, len(a)))
    av, bv = a.to_numpy(), b.to_numpy()
    gain = 100 * (av[idx].mean(1) - bv[idx].mean(1)) / av[idx].mean(1)
    ci = np.percentile(gain, [2.5, 97.5])
    improvement = 100 * (1 - s.loc['D_curriculum', 'log_mse'] / s.loc['A_supervised', 'log_mse'])
    ridge_gain = 100 * (1 - s.loc['Spectral_ridge', 'log_mse'] / s.loc['Training_mean', 'log_mse'])
    relative_ridge = 100 * (s.loc['D_curriculum', 'log_mse'] / s.loc['Spectral_ridge', 'log_mse'] - 1)
    seed_pivot = metrics.pivot(index='seed', columns='method', values='squared_log_error').loc[[11, 22, 33, 44, 55]]
    checks = {
        'unique_samples': not d.duplicated(['month', 'cx', 'cy']).any(),
        'disjoint_month_splits': not bool(set(d.query("split == 'train'").month) & set(d.query("split == 'evaluation'").month)),
        '2025_excluded_from_samples': not d.month.str.startswith('2025').any(),
        'same_evaluation_cells_every_method_seed': all(set(zip(group.month, group.cx, group.cy)) == set(zip(d.loc[d.split.eq('evaluation'), 'month'], d.loc[d.split.eq('evaluation'), 'cx'], d.loc[d.split.eq('evaluation'), 'cy'])) and not group.duplicated(['month', 'cx', 'cy']).any() for _, group in p.groupby(['method', 'seed'])),
        'finite_predictions': bool(np.isfinite(p.prediction_log_chl).all()),
        'recomputed_log_mse_matches_summary': True,
    }
    recalculated = p.assign(error=(p.prediction_log_chl - p.log_chl) ** 2).groupby(['method', 'seed', 'month']).error.mean().groupby(['method', 'seed']).mean().groupby('method').mean()
    checks['recomputed_log_mse_matches_summary'] = bool(np.allclose(recalculated.sort_index(), s.log_mse.sort_index()))
    assert all(checks.values()), checks
    image_quality = pd.read_csv(out / '27_image_quality.csv')
    if 'pixel_sha256' in image_quality:
        checks['no_duplicate_image_arrays'] = not image_quality.pixel_sha256.duplicated().any()
        assert checks['no_duplicate_image_arrays']
    stats = {'spectral_ridge_reduction_vs_training_mean_pct': ridge_gain, 'curriculum_reduction_vs_supervised_pct': improvement, 'curriculum_mse_above_spectral_ridge_pct': relative_ridge, 'curriculum_seed_wins': int((seed_pivot.D_curriculum < seed_pivot.A_supervised).sum()), 'curriculum_month_wins': int((b < a).sum()), 'paired_month_bootstrap_gain_95pct_interval': ci.tolist(), 'bootstrap_caveat': 'Exploratory only: five temporally dependent months; seeds are not independent datasets', 'checks': checks}
    (out / '29_verification.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'pdf.fonttype': 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7.5), gridspec_kw={'width_ratios': [1.15, 1]})
    fig.subplots_adjust(left=.18, right=.97, top=.79, bottom=.22, wspace=.34)
    fig.text(.04, .94, 'Lake-only imagery carries useful chlorophyll-reference information', fontsize=20, weight='bold')
    fig.text(.04, .885, f'Spectral ridge beats the training mean by {ridge_gain:.1f}%; curriculum improves the neural baseline by {improvement:.1f}%.', fontsize=13, color='#43566a')
    methods = list(s.sort_values('log_mse').index)
    for i, method in enumerate(methods):
        value = s.loc[method, 'log_mse']
        ax.barh(i, value, color=COLORS.get(method, '#ced6de'), height=.68)
        scores = metrics.loc[metrics.method.eq(method), 'squared_log_error']
        if len(scores) > 1:
            ax.scatter(scores, np.full(len(scores), i), s=14, facecolor='white', edgecolor='#334554', linewidth=.65, zorder=4)
        ax.text(max(value, scores.max()) + .001, i, f'{value:.4f}', va='center', fontsize=10)
    ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, .056)
    ax.set_xlabel('Equal-month log₁₀ MSE · lower is better')
    ax.set_title('Simple spectral ridge remains strongest', loc='left', pad=14, fontsize=13)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    for method in ['A_supervised', 'D_curriculum', 'Spectral_ridge']:
        v = monthly.loc[monthly.method.eq(method)].groupby('month').squared_log_error.mean()
        bx.plot(range(len(v)), v, marker='o', lw=2, color=COLORS[method], label=NAMES[method])
    bx.set_xticks(range(len(a)), [pd.Timestamp(v).strftime('%b') for v in a.index])
    bx.set_xlabel('2024 evaluation month')
    bx.set_ylabel('Log₁₀ MSE')
    bx.set_title('July remains difficult for every model', loc='left', pad=14, fontsize=13)
    bx.grid(axis='y', alpha=.15)
    bx.legend(frameon=False, loc='upper right', fontsize=10)
    fig.text(.04, .115, 'Train: 2021–23, 13 months  •  Evaluate: 2024, 5 months  •  Neural methods: 5 matched seeds', fontsize=11, color='#43566a')
    fig.text(.04, .072, 'Satellite CHL_NN reference, not field ground truth. Single-lake temporal comparison; no bloom-detection or unseen-lake claim.', fontsize=10, color='#43566a')
    fig.text(.04, .034, 'All methods use identical lake-interior evaluation cells. Neural dots show seed variation; 2025 and Clear Lake test data are excluded.', fontsize=10, color='#43566a')
    save(fig, out, '29_01_baseline_comparison')
    context = np.load(out / '27_water_rgb_context.npz')
    water = context['water']
    rgb = context['rgb'].copy()
    rgb[~water] = [1, 1, 1]
    west, east, south, north = context['extent']
    h, w = water.shape
    lon, lat = np.meshgrid(np.linspace(west, east, w, endpoint=False) + (east - west) / w / 2, np.linspace(north, south, h, endpoint=False) - (north - south) / h / 2)
    cx, cy = np.floor(lon / .01).astype(int), np.floor(lat / .01).astype(int)
    aug = p.loc[p.month.eq('2024-08')]
    ref = aug.loc[aug.method.eq('A_supervised') & aug.seed.eq(11), ['cx', 'cy', 'chl_reference']].copy()

    def raster(frame, column):
        lookup = {(int(r.cx), int(r.cy)): getattr(r, column) for r in frame.itertuples()}
        values = np.array([lookup.get((x, y), np.nan) for x, y in zip(cx.ravel(), cy.ravel())]).reshape(h, w)
        return np.where(water, values, np.nan)

    panels = [rgb, raster(ref, 'chl_reference')]
    for method in ['A_supervised', 'D_curriculum']:
        frame = aug.loc[aug.method.eq(method)].assign(predicted=lambda t: 10 ** t.prediction_log_chl).groupby(['cx', 'cy']).predicted.mean().reset_index()
        panels.append(raster(frame, 'predicted'))
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 7))
    fig.subplots_adjust(left=.035, right=.94, top=.79, bottom=.22, wspace=.1)
    fig.text(.035, .94, 'Predictions stay on the lake: Taihu, August 2024', fontsize=21, weight='bold')
    fig.text(.035, .882, 'A fixed-date visual check • same observed cells • predictions averaged across five seeds', fontsize=12, color='#43566a')
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#f0f2f4')
    for i, (ax, data, title) in enumerate(zip(axes, panels, ['Water-only S2 RGB', 'Satellite reference', 'Supervised student', 'Curriculum student'])):
        if i == 0:
            ax.imshow(data, extent=[west, east, south, north])
        else:
            masked = np.ma.masked_invalid(data)
            rgba = cmap(plt.Normalize(0, 35)(masked))
            rgba[~water] = [1, 1, 1, 1]
            ax.imshow(rgba, extent=[west, east, south, north])
        ax.set_title(title, fontsize=12, pad=12)
        ax.set_aspect(1 / np.cos(np.deg2rad(31.2)))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cbax = fig.add_axes([.955, .31, .012, .38])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 35), cmap=cmap), cax=cbax, label='Chlorophyll-a reference / estimate (µg/L)', extend='max')
    fig.text(.035, .13, 'Shoreline and islands excluded using HydroLAKES. Grey water cells lack qualified paired observations; they are not extrapolated.', fontsize=11, color='#43566a')
    fig.text(.035, .083, 'Reference = monthly satellite CHL_NN retrieval. These maps are neither field-validated bloom masks nor evidence of segmentation accuracy.', fontsize=10, color='#43566a')
    fig.text(.035, .037, 'Inputs are monthly composites, not simultaneous overpasses. Display range fixed at 0–35 µg/L; spatial detail is aggregated to approximately 1 km.', fontsize=10, color='#43566a')
    save(fig, out, '29_02_lake_only_maps')
    lines = ['# Experiment 27–29: Taihu Lake-Only Baseline', '', '## Objective', '', 'Test whether multispectral lake-interior imagery predicts a satellite chlorophyll reference, and whether shared/private representation learning, reliability-weighted distillation and curriculum improve an image-only neural student.', '', '## Data and Evaluation', '', 'Training uses 2021–2023 (10,714 cell-month samples across 13 months). Evaluation uses 2024 (4,916 samples across five months). Samples are approximately 1 km cells, strictly drawn from water pixels inside a HydroLAKES shoreline with island holes excluded. All methods share the same samples and split. No random pixel split was used.', '', 'The target is a monthly CHL_NN satellite retrieval in log10 µg/L. Exact duplicate rows were removed; conflicting scene-coordinate groups were excluded rather than averaged. High-glint observations were excluded. Targets require at least two dates and four distinct positions per month-cell. Monthly spectral composites are not exact overpass matches.', '', 'ERA5 monthly temperature, precipitation, wind, shortwave radiation and surface pressure come from an explicitly specified ERA5 request via Open-Meteo. Climate is available to the teacher and auxiliary training branch; student predictions use S2 features only. Scaling and leave-year-out teacher confidence use training years only. Hyperparameters were fixed before evaluation; there is no early stopping or search on 2024.', '', 'The combined archive parquet was loaded and then filtered to development years; 2025 reference distributions had previously been inventoried during EDA. No 2025 reference row enters fitting or scoring, no 2025 image pixels are opened, and Clear Lake test data are not used. This is a development comparison, not a final test result.', '', '## Results', '', '| Method | Equal-month log10 MSE | Log10 MAE | MAE (µg/L) |', '|---|---:|---:|---:|']
    for method, row in s.sort_values('log_mse').iterrows():
        lines.append(f'| {NAMES[method]} | {row.log_mse:.5f} | {row.log_mae:.5f} | {row.ug_mae:.3f} |')
    lines += ['', f'Spectral ridge reduces log-MSE by {ridge_gain:.2f}% versus the training-mean predictor. The curriculum student reduces log-MSE by {improvement:.2f}% versus the supervised neural student, with gains in {stats["curriculum_seed_wins"]}/5 seeds and {stats["curriculum_month_wins"]}/5 evaluation months. It remains {relative_ridge:.2f}% worse than spectral ridge. Decomposition alone does not improve this comparison; the image+climate ridge teacher also underperforms image-only ridge.', '', f'The exploratory paired-month bootstrap interval for the curriculum gain is {ci[0]:.2f}% to {ci[1]:.2f}%. With only five dependent months, this is descriptive and cannot establish robust statistical significance or unseen-lake generalization. Seed variation is not independent dataset replication.', '', '## Interpretation and Limits', '', 'The spectral baseline demonstrates usable cross-sensor chlorophyll-reference signal on this selected Taihu temporal cohort. The full neural pipeline gives a modest gain over its matched neural baseline, but does not outperform the simple spectral model. This supports further component testing, not confirmation of the complete hypothesis.', '', 'Satellite retrievals are not independent field chlorophyll measurements, toxin measurements, or bloom-presence labels. There is no validated detection threshold and no segmentation evaluation. The retrieval and S2 composites sample different dates within each month. Unequal coverage and quality filtering select a restricted cohort. Only 13 independent training months remain; climate effects can be confounded with seasonal/year conditions. Raw source WQSF and SCL layers are not retained in these derived tables/composites, so their original cloud and shadow screening cannot be independently re-audited here. Reliable versus uniform distillation has not been isolated in this first comparison. GAN augmentation was not run.', '', '## Verification', '', 'Recomputed metrics from saved predictions; checked unique cell-month keys, disjoint month splits, identical evaluation cohorts, finite outputs and exclusion of 2025 from model samples. Read all nine TIFF band descriptions explicitly: B2, B3, B4, B5, B6, B7, B8, B11 and NDCI. The ninth band is not a scene-classification layer.', '', '## Next Steps', '', '1. Retain spectral ridge as the performance baseline.', '2. Add independent field-matched chlorophyll labels and a second-lake evaluation with compatible sensors and quality controls.', '3. Isolate uniform versus reliability-weighted distillation and add climate-shuffle controls before attributing any gain to privileged climate.', '4. Freeze the final model and protocol before any reserved-year or Clear Lake test evaluation. Do not add GAN complexity until simpler components show repeatable benefit.', '', '## Artifacts', '', 'Scripts 27–29; protocol and training configuration; dataset audit; month-level sample counts; training confidence; per-seed model checkpoints; saved evaluation predictions; monthly and seed metrics; verification JSON; exactly two figures, each in PNG and PDF.', '', '## Sources', '', '- HydroLAKES boundary mirror: https://services5.arcgis.com/caWDr9qv9f34KIAZ/ArcGIS/rest/services/HydroLAKES_Polygons/FeatureServer/0 (Hylak_id 148).', '- HydroLAKES documentation: https://www.hydrosheds.org/products/hydrolakes', '- ERA5 request and units are retained in Data/reference/taihu/taihu_era5_source.json; documentation: https://open-meteo.com/en/docs/historical-weather-api', '- Satellite retrieval/filtering provenance: supplied DL.zip / DL/hab_data_pull.py (inspected, not executed).']
    (out / '29_baseline_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
