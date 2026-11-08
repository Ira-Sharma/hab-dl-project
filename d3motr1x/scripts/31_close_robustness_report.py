import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'results/30_robustness')
    args = p.parse_args()
    out = args.output
    summary = pd.read_csv(out / '30_summary.csv')
    fit = pd.read_csv(out / '30_early_late_fit.csv')
    s = summary.set_index(['method', 'condition'])
    conditions = ['clean', 'gain_minus10pct', 'gain_plus10pct', 'noise_1pct_iqr', 'noise_5pct_iqr', 'gain_plus10_noise5']
    changes = {}
    for condition in ['clean', 'gain_plus10_noise5']:
        changes[condition] = 100 * (s.loc[('Overfit_nuisance_removed', condition), 'log_mse'] / s.loc[('Overfit_full_latent_ridge', condition), 'log_mse'] - 1)
    drift = 100 * (s.loc[('Overfit_nuisance_removed', 'gain_plus10_noise5'), 'drift_mse'] / s.loc[('Overfit_full_latent_ridge', 'gain_plus10_noise5'), 'drift_mse'] - 1)
    pair = fit.pivot(index='seed', columns='step', values=['train_log_mse', 'evaluation_log_mse'])
    stats = {'nuisance_removal_clean_mse_change_pct': changes['clean'], 'nuisance_removal_combined_stress_mse_change_pct': changes['gain_plus10_noise5'], 'nuisance_removal_combined_stress_drift_change_pct': drift, 'later_fit_training_improved_seeds': int((pair.train_log_mse[3000] < pair.train_log_mse[600]).sum()), 'later_fit_development_improved_seeds': int((pair.evaluation_log_mse[3000] < pair.evaluation_log_mse[600]).sum()), 'interpretation': 'Nuisance removal reduces sensitivity but does not improve combined-stress accuracy; longer fitting did not demonstrate development deterioration at this budget.'}
    (out / '31_report_verification.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [1.35, 1]})
    fig.subplots_adjust(left=.075, right=.97, top=.78, bottom=.25, wspace=.32)
    fig.text(.05, .94, 'Stable predictions must still preserve the chlorophyll signal', fontsize=21, weight='bold')
    fig.text(.05, .878, 'Synthetic feature stress test • fixed perturbations • three matched seeds • previously used 2024 development data', fontsize=12, color='#43566a')
    for method, color, name in [('Spectral_ridge', '#24415c', 'Spectral ridge'), ('A_supervised', '#7895ae', 'Supervised student'), ('D_curriculum', '#007f78', 'Curriculum student')]:
        ax.plot(range(6), [s.loc[(method, c), 'log_mse'] for c in conditions], marker='o', color=color, label=name, lw=2)
    ax.set_xticks(range(6), ['Clean', 'Gain\n−10%', 'Gain\n+10%', 'Noise\n1% IQR', 'Noise\n5% IQR', 'Gain +10%\n+ noise 5%'])
    ax.set_ylabel('Equal-month log₁₀ MSE · lower is better')
    ax.set_title('Model ranking depends on the disturbance', loc='left', fontsize=13, weight='bold', pad=15)
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, fontsize=10)
    values = [changes['clean'], changes['gain_plus10_noise5'], drift]
    bx.barh(range(3), values, color=['#007f78', '#b96345', '#007f78'], height=.55)
    bx.axvline(0, color='#43566a', lw=1)
    bx.set_yticks(range(3), ['Clean error', 'Combined-stress\nerror', 'Combined-stress\nprediction drift'])
    bx.invert_yaxis()
    bx.set_xlim(-45, 15)
    for i, value in enumerate(values):
        bx.text(value - 1 if value < 0 else value + 1, i, f'{value:+.1f}%', va='center', ha='right' if value < 0 else 'left', fontsize=11)
    bx.set_xlabel('Change after nuisance removal (%)\nNegative = lower; same refitted ridge head control')
    bx.set_title('Lower drift did not yield lower stressed error', loc='left', fontsize=13, weight='bold', pad=15)
    bx.grid(axis='x', alpha=.18)
    bx.set_axisbelow(True)
    fig.text(.05, .145, 'Posthoc decomposition: remove two latent directions fitted to perturbed training pairs; all controls use the same frozen encoder.', fontsize=11, color='#43566a')
    fig.text(.05, .096, 'Longer fitting reduced both training and development error in all three seeds; progressive overfitting was not demonstrated.', fontsize=11, color='#43566a')
    fig.text(.05, .048, 'These are aggregate-feature perturbations, not calibrated cloud/sensor tests. Satellite chlorophyll is a proxy; HAB detection remains unvalidated.', fontsize=10, color='#43566a')
    fig.savefig(out / '31_robustness_summary.png', dpi=300, facecolor='white')
    fig.savefig(out / '31_robustness_summary.pdf', facecolor='white')
    plt.close(fig)
    lines = ['# Experiment 30–31: Extended Fitting and Nuisance Decomposition', '', '## Objective', '', 'Test the proposed overfit-first/posthoc-decomposition idea without assuming that prolonged fitting must help or that removed factors are biological nuisances.', '', '## Methods', '', 'Reproduced the existing spectral ridge and supervised/shared-private/distillation/curriculum students for seeds 11, 22 and 33. Used the same Taihu water-only cohort and five evaluation months. Perturbations were fixed before evaluation: coherent reflectance gain −10%/+10%, independent band noise at 1%/5% of training IQR, and combined +10% gain/5% noise. Three common noise draws were shared by all methods. Stored NDCI was adjusted only by the perturbation-induced change in the coarse red/red-edge ratio; it was not redefined at clean input.', '', 'Separately trained three larger image-only networks for 3,000 fixed updates with no weight decay. Recorded training loss every 300 updates and development performance at 600/3,000 updates without selecting an epoch from those scores. Froze the extended-fit encoder and used paired clean/perturbed training features to identify two latent directions with the largest response. Removed those directions and fitted a ridge head; controlled for head refitting using a full-latent ridge and for dimension reduction using random two-direction removal. This posthoc nuisance experiment is distinct from the prior shared/private climate model.', '', '## Results', '', f'Nuisance removal changed clean MSE by {changes["clean"]:+.2f}%, combined-stress MSE by {changes["gain_plus10_noise5"]:+.2f}% and combined-stress prediction drift by {drift:+.2f}% relative to the same full-latent ridge head. Thus reduced response to perturbation did not establish improved accuracy.', '', '### Equal-month log10 MSE', '', '| Method | Clean | Gain −10% | Gain +10% | Noise 1% IQR | Noise 5% IQR | Combined |', '|---|---:|---:|---:|---:|---:|---:|']
    for method in sorted(summary.method.unique()):
        values = [s.loc[(method, c), 'log_mse'] for c in conditions]
        lines.append('| ' + method + ' | ' + ' | '.join(f'{v:.5f}' for v in values) + ' |')
    lines += ['', 'Longer fitting improved both training and later-year error in all three seeds. Training error was substantially lower than development error, but the proposed fixed training budget did not produce worsening development performance with additional fitting. Therefore the run is an extended-fit diagnostic, not evidence that a deliberately memorized model was successfully rescued. None of the nuisance-removed models consistently beat its original neural prediction head.', '', '## Validation and Limits', '', 'Confirmed original clean predictions, common evaluation cells and perturbations, finite metrics and five months per method/seed/condition/draw. Perturbation scales, normalization, nuisance bases and refitted heads use training years only. The saved inputs and fixed protocol support reproduction. 2025 and Clear Lake data were not accessed.', '', '2024 has already been scored: these are exploratory development results, not new independent validation. Perturbations operate on aggregated features rather than raw images and are not a calibrated satellite noise, cloud or atmospheric model. Holding the chlorophyll reference fixed is an experimental assumption. Synthetic perturbations may accidentally reduce a model bias, so lower stressed error alone is not evidence of physical robustness. Removing sensitive latent directions can remove task signal. Spatial correlation and five evaluation months limit inference. No field HAB, toxicity, segmentation or unseen-lake result is established.', '', '## Decision', '', 'Do not continue unconstrained overfit-and-project experiments. Retain the simple spectral baseline and the modest curriculum observation. Next experiments should preserve the prediction task while learning any nuisance separation, isolate augmentation/consistency benefits and require evidence that the chosen variation is a nuisance. See 32_literature_refined_plan.md for a proposed medicine-inspired protocol; it has not been trained.', '', '## Artifacts', '', 'Fixed protocol, perturbation inputs, three model checkpoints, training histories, early/late diagnostics, complete monthly metrics, summary and verification JSON, one diagnostic figure in PNG/PDF, and the literature-informed next-experiment plan.']
    (out / '31_robustness_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
