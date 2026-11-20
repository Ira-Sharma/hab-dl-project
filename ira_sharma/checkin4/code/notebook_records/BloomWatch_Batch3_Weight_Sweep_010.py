# Batch 3 -- spatial weight comparison, NDCI >= 0.10 ONLY.
# Paste the ENTIRE file into ONE new compute code cell after Batch 2.
# New weights: 0.1, 0.3, 3.0. Reuse baseline (0) and spatial weight 1.
# 90 new runs. Validation chooses weights; tests are descriptive only.
# Finished-run optimizer states are removed. Best models are retained.

from pathlib import Path
from datetime import datetime, timezone
import gc
import hashlib
import json
import shutil
import time
import zipfile
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation, generate_binary_structure
from tqdm import tqdm
from IPython.display import display, FileLink

required = ['OUT', 'b2_registry', 'b2_bce', 'perlake_fit',
            'perlake_predict', 'perlake_load_model', 'masked_loss',
            'spatial_penalty', 'load_clear_split', 'estimate_spatial_scale',
            'test_metrics', 'scene_boundary_f1', 'rgb_for_display', 'error_codes']
missing = [n for n in required if n not in globals()]
assert not missing, f'Missing prior setup: {missing}'
assert torch.cuda.is_available()
assert SEED == 42 and PATCH_SIZE == 32 and CROPS_PER_SCENE == 8
DEVICE = torch.device('cuda:0')
MODEL_PROB_CUTOFF = .50
one_pixel = generate_binary_structure(2, 1)
b3_root = Path(OUT)/'batch3_weight_sweep_ndci010_seed42'
b3_root.mkdir(parents=True, exist_ok=True)
b3_batch2 = Path(OUT)/'batch2_bce_ablation_ndci010_seed42'
b3_new_weights = [.1, .3, 3.]
b3_lakes = ['clear_lake', 'dianchi_lake', 'northern_lake_okeechobee',
            'northern_taihu', 'western_lake_erie']
b3_started = time.perf_counter()

def b3_dice_bce(logits, target, usable):
    logits, target = logits[usable], target[usable]
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    dice = (2*(probability*target).sum()+1)/(probability.sum()+target.sum()+1)
    return bce+(1-dice)

# Original function is retained separately; the wrapper scales it once.
b3_unscaled_penalty = spatial_penalty
def b3_weighted_penalty(logits, inputs, usable, edge_aware):
    return b3_active_weight*b3_unscaled_penalty(
        logits, inputs, usable, edge_aware=edge_aware)

def b3_free_gib():
    return shutil.disk_usage('/compute/working').free/1024**3

def b3_upsert(existing, incoming):
    return pd.concat([existing, incoming], ignore_index=True).drop_duplicates(
        ['split', 'lake', 'method', 'lambda'], keep='last').reset_index(drop=True)

families = pd.read_csv(b3_batch2/'validation_selected_loss_family.csv')
all_previous_selection = pd.read_csv(b3_batch2/'six_configuration_validation_summary.csv')
all_previous_test = pd.read_csv(b3_batch2/'six_configuration_test_summary.csv')
assert len(b2_registry) == 15
b3_selection_parts, b3_test_parts = [], []
b3_family = {}

# Freeze the loss families chosen on validation BEFORE training or test review.
for split in families['split'].unique():
    chosen = families.loc[families['split'].eq(split)]
    assert len(chosen) == 3 and chosen.loss_family.nunique() == 1, (
        'Expected a common validation-selected base loss for this split.', split)
    family = chosen.loss_family.iloc[0]
    assert family in ['BCE', 'BCE+Dice']
    b3_family[split] = family
    val = all_previous_selection.loc[
        all_previous_selection['split'].eq(split)
        & all_previous_selection.loss_family.eq(family)].copy()
    test = all_previous_test.loc[
        all_previous_test['split'].eq(split)
        & all_previous_test.loss_family.eq(family)].copy()
    assert len(val) == len(test) == 15
    for frame in [val, test]:
        frame['lambda'] = np.where(frame.method.eq('Baseline'), 0., 1.)
    for checkpoint in val.checkpoint:
        assert (Path(OUT)/checkpoint).is_file(), checkpoint
    b3_selection_parts.append(val)
    b3_test_parts.append(test)

b3_selection = pd.concat(b3_selection_parts, ignore_index=True)
b3_tests = pd.concat(b3_test_parts, ignore_index=True)
for table, name in [(b3_selection, 'validation_summary.csv'),
                    (b3_tests, 'test_summary.csv')]:
    if (b3_root/name).is_file():
        old = pd.read_csv(b3_root/name)
        old = old.loc[old['lambda'].isin(b3_new_weights)]
        if name.startswith('validation'):
            b3_selection = b3_upsert(table, old)
        else:
            b3_tests = b3_upsert(table, old)

b3_plan = {'threshold': .10, 'seed': 42, 'epochs': 16, 'learning_rate': .0003,
           'new_weights': b3_new_weights, 'reused_weights': [0., 1.],
           'loss_families': b3_family,
           'selection': 'One common weight per split/method, maximizing equal-weight lake mean validation macro-F1; ties prefer weaker weight.'}
plan_path = b3_root/'experiment_plan.json'
if plan_path.is_file():
    assert json.loads(plan_path.read_text()) == b3_plan
else:
    plan_path.write_text(json.dumps(b3_plan, indent=2))
print('Frozen base losses:', b3_family)
print(f'Free disk: {b3_free_gib():.2f} GiB. Queue: 90 NEW runs.', flush=True)

def b3_test_run(checkpoint, test, folder, meta, mean, std):
    model, epoch = perlake_load_model(checkpoint)
    cache = folder/'test_per_scene.csv'
    cached = pd.read_csv(cache) if cache.is_file() else None
    valid = (cached is not None and len(cached) == len(test)
             and set(cached.filename) == set(test.filename)
             and cached.epoch.eq(epoch).all()
             and np.allclose(cached['lambda'], meta['lambda']))
    if valid:
        scores = cached
    else:
        rows = []
        for scene in tqdm(test.itertuples(index=False), total=len(test),
                          desc=f"Test {meta['split']}/{meta['lake']}/{meta['method']}/{meta['lambda']}"):
            pred, ref, usable = perlake_predict(model, scene, mean, std, '010')
            tn = int((usable & ~ref & ~pred).sum())
            fp = int((usable & ~ref & pred).sum())
            fn = int((usable & ref & ~pred).sum())
            tp = int((usable & ref & pred).sum())
            n = tn+fp+fn+tp
            rows.append({**meta, 'epoch': epoch, 'filename': scene.filename,
                'date_utc': scene.date_utc, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                **test_metrics(tn, fp, fn, tp),
                'boundary_f1': scene_boundary_f1(pred, ref, usable),
                'reference_pct': 100*(tp+fn)/n, 'extra_flagged_pct': 100*fp/n,
                'predicted_positive_pct': 100*(tp+fp)/n})
        scores = pd.DataFrame(rows)
        scores.to_csv(cache, index=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    tn, fp, fn, tp = [int(scores[c].sum()) for c in ['tn', 'fp', 'fn', 'tp']]
    n = tn+fp+fn+tp
    return {**meta, 'epoch': epoch, 'test_scenes': len(scores),
        **test_metrics(tn, fp, fn, tp),
        'mean_boundary_f1': scores.boundary_f1.mean(),
        'boundary_scenes': int(scores.boundary_f1.notna().sum()),
        'reference_pct': 100*(tp+fn)/n, 'extra_flagged_pct': 100*fp/n,
        'predicted_positive_pct': 100*(tp+fp)/n}

b3_context = ['clear', 'train_scenes', 'val_scenes', 'band_mean', 'band_std',
              'sigma', 'masked_loss', 'spatial_penalty']
b3_previous = {n: globals()[n] for n in b3_context if n in globals()}
b3_counter = 0
try:
    spatial_penalty = b3_weighted_penalty
    for split, lake, fold, _, _, normalization_path in b2_registry:
        print(f'\nWEIGHT SWEEP · {split} · {lake}', flush=True)
        task_root = b3_root/split/lake
        task_root.mkdir(parents=True, exist_ok=True)
        clear = fold.loc[fold.split.isin(['train', 'validation'])].copy()
        test = fold.loc[fold.split.eq('test')].sort_values(['date_utc', 'filename']).reset_index(drop=True)
        for col in ['tiff_path', 'mask_path']:
            assert all(Path(p).is_file() for p in fold[col])
        fold.to_csv(task_root/'scene_split.csv', index=False)
        train_scenes = load_clear_split('train')
        val_scenes = load_clear_split('validation')
        with np.load(normalization_path) as z:
            band_mean, band_std = z['mean'].copy(), z['std'].copy()
        np.savez(task_root/'train_band_normalization.npz', mean=band_mean, std=band_std)
        sigma = float(estimate_spatial_scale())
        assert np.isfinite(sigma) and sigma > 0
        masked_loss = b2_bce if b3_family[split] == 'BCE' else b3_dice_bce
        signature = hashlib.sha256(fold[['lake', 'filename', 'split']].sort_values(
            ['lake', 'filename']).to_csv(index=False).encode()).hexdigest()

        for weight in b3_new_weights:
            b3_active_weight = weight
            for method in ['H2', 'H3']:
                b3_counter += 1
                run_dir = task_root/('lambda_'+str(weight).replace('.', 'p'))/method
                run_dir.mkdir(parents=True, exist_ok=True)
                config = dict(split=split, lake=lake, method=method,
                    loss_family=b3_family[split], spatial_lambda=weight,
                    ndci_cutoff=.10, seed=42, epochs=16, learning_rate=.0003,
                    sigma=sigma, split_sha256=signature)
                config_path = run_dir/'config.json'
                if config_path.is_file():
                    assert json.loads(config_path.read_text()) == config, run_dir
                else:
                    config_path.write_text(json.dumps(config, indent=2))

                # Approximately 48 MiB best + 143 MiB optimizer/model + temporary writes.
                # Reserve additional space for remaining best models and the final ZIP.
                complete = (run_dir/'best.pt').is_file() and (run_dir/'history.csv').is_file()
                if complete:
                    complete = len(pd.read_csv(run_dir/'history.csv')) == 16
                if not complete:
                    required_gib = .8 + (90-b3_counter)*.055
                    assert b3_free_gib() >= required_gib, (
                        f'Not enough disk space: {b3_free_gib():.2f} GiB free; '
                        f'{required_gib:.2f} GiB reserved. Progress is saved; free space and rerun.')
                    # An interruption between best and last writes cannot be resumed
                    # exactly. Preserve the orphan and restart this run from initialization.
                    if not (run_dir/'last.pt').is_file():
                        for filename in ['best.pt', 'history.csv']:
                            source = run_dir/filename
                            if source.is_file():
                                source.replace(run_dir/('unresumable_'+filename))
                        (run_dir/'test_per_scene.csv').unlink(missing_ok=True)
                print(f'RUN {b3_counter}/90 · {method} · lambda={weight} · '
                      f'{b3_free_gib():.2f} GiB free', flush=True)
                history = perlake_fit(method, '010', run_dir)
                checkpoint = run_dir/'best.pt'
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                best = saved['metrics']
                assert len(history) == 16
                assert int(best['epoch']) == int(history.loc[history.val_macro_f1.idxmax(), 'epoch'])
                del saved
                meta = dict(split=split, lake=lake, method=method,
                    loss_family=b3_family[split], ndci_cutoff=.10, prob_cutoff=.50,
                    seed=42, **{'lambda': weight})
                selected = {**meta, 'epoch': int(best['epoch']),
                    'val_macro_f1': float(best['val_macro_f1']),
                    'val_bloom_iou': float(best['val_bloom_iou']),
                    'checkpoint': str(checkpoint.relative_to(Path(OUT)))}
                b3_selection = b3_upsert(b3_selection, pd.DataFrame([selected]))
                b3_selection.to_csv(b3_root/'validation_summary.csv', index=False)
                # Keep history and best model. This run no longer needs optimizer state.
                (run_dir/'last.pt').unlink(missing_ok=True)
                summary = b3_test_run(checkpoint, test, run_dir, meta, band_mean, band_std)
                b3_tests = b3_upsert(b3_tests, pd.DataFrame([summary]))
                b3_tests.to_csv(b3_root/'test_summary.csv', index=False)
                # Both terms are logged by the trainer; spatial term ALREADY includes lambda.
                terms = history[['epoch', 'train_base_loss', 'train_spatial_loss']].copy()
                terms['weighted_spatial_to_base_ratio'] = terms.train_spatial_loss/terms.train_base_loss.clip(lower=1e-12)
                terms.to_csv(run_dir/'loss_term_balance.csv', index=False)
                fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout='constrained')
                axes[0].plot(history.epoch, history.val_macro_f1, label='Validation macro-F1')
                axes[0].plot(history.epoch, history.val_bloom_iou, label='Validation bloom IoU')
                axes[1].plot(terms.epoch, terms.train_base_loss, label='Base loss')
                axes[1].plot(terms.epoch, terms.train_spatial_loss, label='Weighted spatial loss')
                for ax in axes:
                    ax.set_xlabel('Epoch')
                    ax.grid(alpha=.2)
                    ax.legend(fontsize=8)
                fig.suptitle(f'{split} / {lake} / {method} / lambda={weight:g}')
                fig.savefig(run_dir/'training_history.png', dpi=150)
                plt.close(fig)

        del train_scenes, val_scenes
        gc.collect()
        torch.cuda.empty_cache()
finally:
    for name in b3_context:
        if name in b3_previous:
            globals()[name] = b3_previous[name]
        else:
            globals().pop(name, None)

assert len(b3_selection) == len(b3_tests) == 135
# Add baseline as the lambda=0 option for BOTH spatial methods, without training.
baseline_candidates = b3_selection.loc[b3_selection.method.eq('Baseline')]
candidate_parts = [b3_selection.loc[~b3_selection.method.eq('Baseline')]]
for method in ['H2', 'H3']:
    candidate_parts.append(baseline_candidates.assign(method=method))
b3_candidates = pd.concat(candidate_parts, ignore_index=True)
b3_val_means = b3_candidates.groupby(['split', 'method', 'lambda'], as_index=False)[
    ['val_macro_f1', 'val_bloom_iou']].mean()
b3_winners = b3_val_means.sort_values(
    ['split', 'method', 'val_macro_f1', 'lambda'],
    ascending=[True, True, False, True]).drop_duplicates(['split', 'method'])
b3_val_means.to_csv(b3_root/'validation_weight_comparison.csv', index=False)
b3_winners.to_csv(b3_root/'validation_selected_weights.csv', index=False)
metrics = ['macro_f1', 'bloom_iou', 'precision', 'recall', 'mean_boundary_f1', 'extra_flagged_pct']
b3_test_means = b3_tests.groupby(['split', 'method', 'lambda'], as_index=False)[metrics].mean()
b3_test_means.to_csv(b3_root/'descriptive_test_weight_comparison.csv', index=False)

for split in b3_family:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for method, color in [('H2', '#087F8C'), ('H3', '#7041A6')]:
        val = b3_val_means.loc[b3_val_means['split'].eq(split) & b3_val_means.method.eq(method)].sort_values('lambda')
        test = b3_test_means.loc[b3_test_means['split'].eq(split) & b3_test_means.method.eq(method)].copy()
        baseline = b3_test_means.loc[b3_test_means['split'].eq(split) & b3_test_means.method.eq('Baseline')]
        test = pd.concat([baseline.assign(method=method), test]).sort_values('lambda')
        for ax, data, metric, title in [
            (axes[0], val, 'val_macro_f1', 'Validation macro-F1: weight selection'),
            (axes[1], test, 'bloom_iou', 'Test IoU: descriptive'),
            (axes[2], test, 'mean_boundary_f1', 'Test boundary F1: descriptive')]:
            ax.plot(data['lambda'], data[metric], 'o-', label=method, color=color)
            ax.set_xscale('symlog', linthresh=.1)
            ax.set_xticks([0, .1, .3, 1, 3], ['0', '0.1', '0.3', '1', '3'])
            ax.set(xlabel='Spatial weight lambda', title=title)
            ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle(f'{split} · {b3_family[split]} · equal-weight lake averages · NDCI ≥ 0.10')
    fig.savefig(b3_root/f'{split}_weight_comparison.png', dpi=200)
    plt.close(fig)

# Matched error maps use weights selected ABOVE from validation only.
def b3_maps(split, lake, test, mean, std, cases, configurations, folder):
    palette = ['#CBD5E1', '#F5F9FC', '#E34D28', '#7041A6', '#128571']
    cmap, norm = ListedColormap(palette), BoundaryNorm(np.arange(-.5, 5.5), 5)
    fig, axes = plt.subplots(3, 5, figsize=(17, 13))
    manifest, crops = test.set_index('filename', verify_integrity=True), {}
    for r, case in enumerate(cases.itertuples(index=False)):
        scene = manifest.loc[case.filename]
        with np.load(scene.mask_path, allow_pickle=False) as z:
            usable, ref = z['usable'].astype(bool), z['candidate_010'].astype(bool)
        yy, xx = np.where(usable)
        crop = np.s_[max(0, yy.min()-12):min(usable.shape[0], yy.max()+13),
                     max(0, xx.min()-12):min(usable.shape[1], xx.max()+13)]
        crops[case.filename] = crop
        refmap = np.zeros(usable.shape, dtype=np.uint8)
        refmap[usable & ~ref] = 1
        refmap[usable & ref] = 4
        axes[r, 0].imshow(rgb_for_display(scene.tiff_path)[crop])
        axes[r, 0].set_title(f'{case.case}\n{pd.to_datetime(case.date_utc).strftime("%d %b %Y")}', fontsize=10)
        axes[r, 1].imshow(refmap[crop], cmap=cmap, norm=norm, interpolation='nearest')
        axes[r, 1].set_title(f'Reference\nCoverage {100*ref[usable].mean():.3g}%', fontsize=10)
    for col, (label, checkpoint) in enumerate(configurations, 2):
        model, _ = perlake_load_model(checkpoint)
        for r, case in enumerate(cases.itertuples(index=False)):
            pred, ref, usable = perlake_predict(model, manifest.loc[case.filename], mean, std, '010')
            tp, fp, fn = [int(a.sum()) for a in [usable & ref & pred, usable & ~ref & pred, usable & ref & ~pred]]
            iou = tp/(tp+fp+fn) if tp+fp+fn else np.nan
            axes[r, col].imshow(error_codes(pred, ref, usable)[crops[case.filename]], cmap=cmap, norm=norm, interpolation='nearest')
            axes[r, col].set_title(f'{label}\nIoU {iou:.3f} · Extra {100*fp/usable.sum():.3g}%', fontsize=10)
        del model
        torch.cuda.empty_cache()
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(f'{split} · {lake.replace("_", " ").title()} · validation-selected weights · NDCI ≥ 0.10')
    fig.subplots_adjust(top=.91, bottom=.08, hspace=.4, wspace=.12)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(palette,
        ['Ignored', 'True negative', 'False positive', 'False negative', 'True positive'])],
        loc='lower center', ncol=5, frameon=False)
    fig.savefig(folder/'validation_selected_weight_error_maps.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

b3_selected_test_rows = []
for split, lake, fold, _, _, norm_path in b2_registry:
    task = b3_selection.loc[b3_selection['split'].eq(split) & b3_selection.lake.eq(lake)]
    base = task.loc[task.method.eq('Baseline')].iloc[0]
    configs = [('Baseline (lambda=0)', Path(OUT)/base.checkpoint)]
    for method in ['H2', 'H3']:
        weight = float(b3_winners.loc[b3_winners['split'].eq(split) & b3_winners.method.eq(method), 'lambda'].iloc[0])
        selected_method = 'Baseline' if weight == 0 else method
        row = task.loc[task.method.eq(selected_method) & np.isclose(task['lambda'], weight)].iloc[0]
        configs.append((f'{method} lambda={weight:g}', Path(OUT)/row.checkpoint))
        score = b3_tests.loc[b3_tests['split'].eq(split) & b3_tests.lake.eq(lake)
            & b3_tests.method.eq(selected_method) & np.isclose(b3_tests['lambda'], weight)].iloc[0].to_dict()
        score.update(method=method, **{'lambda': weight})
        b3_selected_test_rows.append(score)
    with np.load(norm_path) as z:
        mean, std = z['mean'], z['std']
    cases = pd.read_csv(b3_batch2/split/lake/'selected_cases.csv')
    test = fold.loc[fold.split.eq('test')]
    b3_maps(split, lake, test, mean, std, cases, configs, b3_root/split/lake)
pd.DataFrame(b3_selected_test_rows).to_csv(b3_root/'validation_selected_weights_test_results.csv', index=False)
print('\nValidation-selected weights (lambda=0 means baseline preferred):')
display(b3_winners.round(4))
print('Descriptive test results across weights:')
display(b3_test_means.round(4))

stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
b3_zip = Path('/compute/working')/f'BloomWatch_Batch3_Weights_010_results_{stamp}.zip'
review_files = sorted(p for p in b3_root.rglob('*') if p.is_file()
                      and p.suffix.lower() in {'.csv', '.png', '.json'})
with zipfile.ZipFile(b3_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
    for path in review_files:
        archive.write(path, arcname=str(path.relative_to(b3_root)))
with zipfile.ZipFile(b3_zip) as archive:
    assert archive.testzip() is None
print('\nBATCH 3 COMPLETE')
print(f'Elapsed: {(time.perf_counter()-b3_started)/60:.1f} minutes')
print(f'Free disk: {b3_free_gib():.2f} GiB')
print(f'Results ZIP: {b3_zip.stat().st_size/1024**2:.1f} MiB')
print('Download and upload this ZIP here before Batch 4:')
display(FileLink(str(b3_zip)))
