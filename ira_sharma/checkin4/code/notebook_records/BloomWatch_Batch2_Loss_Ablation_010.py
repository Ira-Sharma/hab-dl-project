# Batch 2: BCE-only loss ablation, NDCI >= 0.10 only.
# Paste this entire file into ONE new compute code cell after Batch 1.
# 45 new runs: 3 split types x 5 lakes x BCE/BCE+H2/BCE+H3.
# Earlier BCE+Dice results are reused. All outputs stay in a new folder.

from pathlib import Path
from datetime import datetime, timezone
import gc
import hashlib
import json
import time
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation, generate_binary_structure
from tqdm.auto import tqdm
from IPython.display import display, FileLink

required = ['OUT', 'SEED', 'PATCH_SIZE', 'CROPS_PER_SCENE',
            'perlake_fit', 'perlake_predict', 'perlake_load_model',
            'load_clear_split', 'estimate_spatial_scale', 'masked_loss',
            'test_metrics', 'scene_boundary_f1', 'rgb_for_display',
            'error_codes', 'scene_splits', 'year_splits', 'lolo_folds']
missing = [name for name in required if name not in globals()]
assert not missing, f'Required earlier setup missing: {missing}'
assert torch.cuda.is_available()
assert SEED == 42 and PATCH_SIZE == 32 and CROPS_PER_SCENE == 8
DEVICE = torch.device('cuda:0')
one_pixel = generate_binary_structure(2, 1)
MODEL_PROB_CUTOFF = 0.50
root = Path(OUT)
b2_root = root / 'batch2_bce_ablation_ndci010_seed42'
b2_root.mkdir(parents=True, exist_ok=True)
b2_methods = ['Baseline', 'H2', 'H3']
b2_lakes = ['clear_lake', 'dianchi_lake', 'northern_lake_okeechobee',
            'northern_taihu', 'western_lake_erie']
b2_started = time.perf_counter()

def b2_bce(logits, target, usable):
    # Identical usable-pixel BCE term to the original loss; only Dice removed.
    return F.binary_cross_entropy_with_logits(logits[usable], target[usable])

def b2_read_selection(path):
    frame = pd.read_csv(path).rename(columns={'held_out_lake': 'lake'})
    frame = frame.loc[np.isclose(frame.ndci_cutoff, 0.10)].copy()
    assert len(frame) == 15
    assert not frame.duplicated(['lake', 'method']).any()
    return frame

b2_sources = {
    'per_lake': {
        'selection': root/'per_lake_spatial_seed42_lambda1/validation_summary.csv',
        'summary': root/'per_lake_spatial_seed42_lambda1/test_summary_by_lake.csv',
        'scenes': root/'per_lake_spatial_seed42_lambda1/test_per_scene.csv',
    },
    'yearwise': {
        'selection': root/'yearwise_spatial_seed42_lambda1/validation_summary.csv',
        'summary': root/'yearwise_spatial_seed42_lambda1/held_out_2025/test_summary_by_lake.csv',
        'scenes': root/'yearwise_spatial_seed42_lambda1/held_out_2025/test_per_scene.csv',
    },
    'leave_one_lake_out': {
        'selection': root/'leave_one_lake_out/ndci_010/spatial_validation_summary.csv',
        'summary': root/'leave_one_lake_out/ndci_010/spatial_test_seed42_lambda1/test_summary_by_lake.csv',
        'scenes': root/'leave_one_lake_out/ndci_010/spatial_test_seed42_lambda1/test_per_scene.csv',
    },
}
b2_registry = []
b2_old_summaries = []
for split, source in b2_sources.items():
    for path in source.values():
        assert path.is_file(), f'Missing completed results: {path}'
    source['selected'] = b2_read_selection(source['selection'])
    old = pd.read_csv(source['summary'])
    if 'ndci_cutoff' in old:
        old = old.loc[np.isclose(old.ndci_cutoff, 0.10)].copy()
    else:
        old['ndci_cutoff'] = 0.10
    assert len(old) == 15
    old['split'] = split
    old['loss_family'] = 'BCE+Dice'
    b2_old_summaries.append(old)
    source['old_scenes'] = pd.read_csv(source['scenes'])
    if 'ndci_cutoff' in source['old_scenes']:
        source['old_scenes'] = source['old_scenes'].loc[
            np.isclose(source['old_scenes'].ndci_cutoff, 0.10)].copy()

    for lake in b2_lakes:
        if split == 'per_lake':
            fold = scene_splits.loc[scene_splits.lake.eq(lake)].copy()
        elif split == 'yearwise':
            fold = year_splits.loc[year_splits.lake.eq(lake)].copy()
        else:
            fold = lolo_folds[lake].copy()
        assert set(fold.split) == {'train', 'validation', 'test'}
        assert not fold.duplicated(['lake', 'filename']).any()
        for column in ['tiff_path', 'mask_path']:
            assert all(Path(p).is_file() for p in fold[column]), (split, lake, column)
        if split == 'leave_one_lake_out':
            assert not fold.loc[fold.split.ne('test'), 'lake'].eq(lake).any()
            assert fold.loc[fold.split.eq('test'), 'lake'].eq(lake).all()
        selected = source['selected'].loc[source['selected'].lake.eq(lake)]
        assert set(selected.method) == set(b2_methods)
        checkpoints = {r.method: root/r.checkpoint
                       for r in selected.itertuples(index=False)}
        assert all(p.is_file() for p in checkpoints.values())
        # Use exactly the normalization of this split/lake's original baseline.
        norm_candidates = [p/'train_band_normalization.npz'
                           for p in checkpoints['Baseline'].parents
                           if p == root or root in p.parents]
        norm_path = next((p for p in norm_candidates if p.is_file()), None)
        assert norm_path is not None, (split, lake, 'normalization missing')
        b2_registry.append((split, lake, fold, selected, checkpoints, norm_path))

print('Preflight passed: 15 split/lake tasks; 45 new 0.10-only runs.', flush=True)
pd.DataFrame([{'split': s, 'lake': l, **f.split.value_counts().to_dict()}
              for s, l, f, *_ in b2_registry]).to_csv(
    b2_root/'split_audit.csv', index=False)

def b2_summary(scores, split, lake, method, epoch):
    tn, fp, fn, tp = [int(scores[c].sum()) for c in ['tn', 'fp', 'fn', 'tp']]
    n = tn+fp+fn+tp
    return {
        'split': split, 'lake': lake, 'method': method,
        'loss_family': 'BCE', 'ndci_cutoff': 0.10, 'prob_cutoff': 0.50,
        'seed': 42, 'lambda': 0.0 if method == 'Baseline' else 1.0,
        'epoch': epoch, 'test_scenes': len(scores),
        **test_metrics(tn, fp, fn, tp),
        'mean_boundary_f1': scores.boundary_f1.mean(),
        'boundary_scenes': int(scores.boundary_f1.notna().sum()),
        'reference_pct': 100*(tp+fn)/n, 'extra_flagged_pct': 100*fp/n,
        'predicted_positive_pct': 100*(tp+fp)/n,
    }

def b2_maps(test, cases, configurations, mean, std, folder, title):
    # Same baseline-selected scenes for all SIX loss configurations.
    palette = ['#CBD5E1', '#F5F9FC', '#E34D28', '#7041A6', '#128571']
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(-0.5, 5.5), 5)
    manifest = test.set_index('filename', verify_integrity=True)
    fig, axes = plt.subplots(3, 8, figsize=(27, 13))
    crops = {}
    for r, case in enumerate(cases.itertuples(index=False)):
        scene = manifest.loc[case.filename]
        with np.load(scene.mask_path, allow_pickle=False) as z:
            usable = z['usable'].astype(bool)
            ref = z['candidate_010'].astype(bool)
        yy, xx = np.where(usable)
        crop = np.s_[max(0, yy.min()-12):min(usable.shape[0], yy.max()+13),
                     max(0, xx.min()-12):min(usable.shape[1], xx.max()+13)]
        crops[case.filename] = crop
        refmap = np.zeros(usable.shape, dtype=np.uint8)
        refmap[usable & ~ref] = 1
        refmap[usable & ref] = 4
        date = pd.to_datetime(case.date_utc).strftime('%d %b %Y')
        axes[r, 0].imshow(rgb_for_display(scene.tiff_path)[crop])
        axes[r, 0].set_title(f'{case.case}\n{date}', fontsize=9)
        axes[r, 1].imshow(refmap[crop], cmap=cmap, norm=norm, interpolation='nearest')
        axes[r, 1].set_title(f'Reference\nCoverage {100*ref[usable].mean():.3g}%', fontsize=9)
    for col, (family, method, checkpoint) in enumerate(configurations, start=2):
        model, _ = perlake_load_model(checkpoint)
        for r, case in enumerate(cases.itertuples(index=False)):
            pred, ref, usable = perlake_predict(
                model, manifest.loc[case.filename], mean, std, '010')
            tp = int((usable & ref & pred).sum())
            fp = int((usable & ~ref & pred).sum())
            fn = int((usable & ref & ~pred).sum())
            iou = tp/(tp+fp+fn) if tp+fp+fn else np.nan
            axes[r, col].imshow(error_codes(pred, ref, usable)[crops[case.filename]],
                                cmap=cmap, norm=norm, interpolation='nearest')
            label = family if method == 'Baseline' else f'{family}+{method}'
            axes[r, col].set_title(f'{label}\nIoU {iou:.3f} · Extra {100*fp/usable.sum():.3g}%', fontsize=9)
        del model
        torch.cuda.empty_cache()
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(title+' · NDCI ≥ 0.10', fontsize=15, fontweight='bold')
    fig.subplots_adjust(top=.90, bottom=.08, hspace=.40, wspace=.12)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(palette,
               ['Ignored', 'True negative', 'False positive', 'False negative', 'True positive'])],
               loc='lower center', ncol=5, frameon=False)
    fig.savefig(folder/'six_configuration_error_maps.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

b2_context_names = ['clear', 'train_scenes', 'val_scenes', 'band_mean', 'band_std',
                    'sigma', 'masked_loss']
b2_previous = {n: globals()[n] for n in b2_context_names if n in globals()}
b2_selection_rows, b2_summary_rows, b2_scene_frames = [], [], []
try:
    # The existing trainer calls this global; restore the original in finally.
    masked_loss = b2_bce
    for task_index, (split, lake, fold, old_selected, old_checkpoints, norm_path) in enumerate(b2_registry, 1):
        folder = b2_root/split/lake
        folder.mkdir(parents=True, exist_ok=True)
        fold.to_csv(folder/'scene_split.csv', index=False)
        clear = fold.loc[fold.split.isin(['train', 'validation'])].copy()
        test = fold.loc[fold.split.eq('test')].sort_values(['date_utc', 'filename']).reset_index(drop=True)
        print(f'\nTASK {task_index}/15 · {split} · {lake}', flush=True)
        train_scenes = load_clear_split('train')
        val_scenes = load_clear_split('validation')
        with np.load(norm_path) as z:
            band_mean, band_std = z['mean'].copy(), z['std'].copy()
        sigma = float(estimate_spatial_scale())
        np.savez(folder/'train_band_normalization.npz', mean=band_mean, std=band_std)
        fingerprint = hashlib.sha256(
            fold[['lake', 'filename', 'split']].sort_values(['lake', 'filename']).to_csv(index=False).encode()
        ).hexdigest()
        config = dict(split=split, lake=lake, loss_family='BCE', seed=42,
                      epochs=16, learning_rate=3e-4, ndci_cutoff=.10,
                      prob_cutoff=.50, spatial_lambda=1., sigma=sigma,
                      split_sha256=fingerprint)
        config_path = folder/'config.json'
        if config_path.is_file():
            assert json.loads(config_path.read_text()) == config, f'Changed config: {folder}'
        else:
            config_path.write_text(json.dumps(config, indent=2))
        new_checkpoints = {}
        for method in b2_methods:
            history = perlake_fit(method, '010', folder/method)
            checkpoint = folder/method/'best.pt'
            new_checkpoints[method] = checkpoint
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            metrics = saved['metrics']
            epoch = int(metrics['epoch'])
            assert epoch == int(history.loc[history.val_macro_f1.idxmax(), 'epoch'])
            b2_selection_rows.append(dict(
                split=split, lake=lake, method=method, loss_family='BCE',
                ndci_cutoff=.10, prob_cutoff=.50, seed=42,
                **{'lambda': 0. if method == 'Baseline' else 1.},
                epoch=epoch, val_macro_f1=float(metrics['val_macro_f1']),
                val_bloom_iou=float(metrics['val_bloom_iou']),
                checkpoint=str(checkpoint.relative_to(root))))
            del saved
            pd.DataFrame(b2_selection_rows).to_csv(b2_root/'validation_summary.csv', index=False)

            # Cache one completed evaluation per configuration.
            cache = folder/method/'test_per_scene.csv'
            scores = pd.read_csv(cache) if cache.is_file() else None
            valid_cache = (scores is not None and len(scores) == len(test)
                           and set(scores.filename) == set(test.filename)
                           and scores.epoch.eq(epoch).all()
                           and scores.method.eq(method).all())
            if not valid_cache:
                model, _ = perlake_load_model(checkpoint)
                rows = []
                for scene in tqdm(test.itertuples(index=False), total=len(test),
                                  desc=f'{split} · {lake} · BCE/{method}'):
                    pred, ref, usable = perlake_predict(model, scene, band_mean, band_std, '010')
                    tn = int((usable & ~ref & ~pred).sum())
                    fp = int((usable & ~ref & pred).sum())
                    fn = int((usable & ref & ~pred).sum())
                    tp = int((usable & ref & pred).sum())
                    n = tn+fp+fn+tp
                    rows.append(dict(split=split, lake=lake, method=method,
                        loss_family='BCE', ndci_cutoff=.10, prob_cutoff=.50,
                        filename=scene.filename, date_utc=scene.date_utc, epoch=epoch,
                        tn=tn, fp=fp, fn=fn, tp=tp, **test_metrics(tn, fp, fn, tp),
                        boundary_f1=scene_boundary_f1(pred, ref, usable),
                        reference_pct=100*(tp+fn)/n, extra_flagged_pct=100*fp/n,
                        predicted_positive_pct=100*(tp+fp)/n))
                scores = pd.DataFrame(rows)
                scores.to_csv(cache, index=False)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            b2_summary_rows.append(b2_summary(scores, split, lake, method, epoch))
            b2_scene_frames.append(scores)
            pd.DataFrame(b2_summary_rows).to_csv(b2_root/'bce_test_summary.csv', index=False)

            # Compare the matching original and new training curves.
            old_path = old_checkpoints[method].parent/'history.csv'
            old_history = pd.read_csv(old_path)
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
            for ax, metric in zip(axes, ['val_macro_f1', 'val_bloom_iou']):
                ax.plot(old_history.epoch, old_history[metric], label='BCE+Dice')
                ax.plot(history.epoch, history[metric], label='BCE')
                ax.set(xlabel='Epoch', title=metric)
                ax.grid(alpha=.2)
            axes[0].legend()
            fig.suptitle(f'{split} · {lake} · {method} · NDCI ≥ 0.10')
            fig.savefig(folder/method/'loss_ablation_validation.png', dpi=180)
            plt.close(fig)

        old_scenes = b2_sources[split]['old_scenes']
        cases = old_scenes.loc[old_scenes.lake.eq(lake) & old_scenes.method.eq('Baseline')].copy()
        cases = cases.loc[(cases.tp+cases.fn).gt(0) & cases.bloom_iou.notna()].sort_values(
            ['bloom_iou', 'date_utc', 'filename'])
        assert len(cases) >= 3
        cases = cases.iloc[np.rint(np.array([.1, .5, .9])*(len(cases)-1)).astype(int)].copy()
        cases['case'] = ['Low overlap baseline case', 'Median overlap baseline case', 'High overlap baseline case']
        cases.to_csv(folder/'selected_cases.csv', index=False)
        configurations = [('BCE+Dice', m, old_checkpoints[m]) for m in b2_methods]
        configurations += [('BCE', m, new_checkpoints[m]) for m in b2_methods]
        b2_maps(test, cases, configurations, band_mean, band_std, folder,
                f'{split} · {lake.replace("_", " ").title()}')
        print(f'Finished task {task_index}/15; plots saved.', flush=True)
        del train_scenes, val_scenes
        gc.collect()
        torch.cuda.empty_cache()
finally:
    for name in b2_context_names:
        if name in b2_previous:
            globals()[name] = b2_previous[name]
        else:
            globals().pop(name, None)

# Combined comparison includes the 45 ORIGINAL and 45 NEW configurations.
b2_new_summary = pd.DataFrame(b2_summary_rows)
assert len(b2_new_summary) == 45
b2_all_summary = pd.concat(b2_old_summaries+[b2_new_summary], ignore_index=True)
assert len(b2_all_summary) == 90
b2_all_summary.to_csv(b2_root/'six_configuration_test_summary.csv', index=False)
pd.concat(b2_scene_frames, ignore_index=True).to_csv(b2_root/'bce_test_per_scene.csv', index=False)
original_selections = [v['selected'].assign(split=s, loss_family='BCE+Dice')
                       for s, v in b2_sources.items()]
b2_all_selection = pd.concat(original_selections+[pd.DataFrame(b2_selection_rows)], ignore_index=True)
b2_all_selection.to_csv(b2_root/'six_configuration_validation_summary.csv', index=False)

metrics = ['macro_f1', 'bloom_iou', 'precision', 'recall',
           'mean_boundary_f1', 'extra_flagged_pct', 'predicted_positive_pct']
b2_means = b2_all_summary.groupby(['split', 'loss_family', 'method'])[metrics].mean().reset_index()
b2_means.to_csv(b2_root/'equal_weight_lake_means.csv', index=False)
# Validation-only family selection: one common family per split/method.
# Test metrics above are descriptive and never enter this selection.
val_means = b2_all_selection.groupby(['split', 'method', 'loss_family'])[
    ['val_macro_f1', 'val_bloom_iou']].mean().reset_index()
val_means.to_csv(b2_root/'validation_equal_weight_lake_means.csv', index=False)
winners = val_means.sort_values(
    ['split', 'method', 'val_macro_f1', 'loss_family'],
    ascending=[True, True, False, True]).drop_duplicates(['split', 'method'])
winners.to_csv(b2_root/'validation_selected_loss_family.csv', index=False)

for split in b2_sources:
    summary = b2_all_summary.loc[b2_all_summary.split.eq(split)].copy()
    summary['configuration'] = summary.loss_family+' / '+summary.method
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout='constrained')
    labels = list(dict.fromkeys(summary.configuration))
    x = np.arange(5)
    width = .13
    for ax, metric in zip(axes, ['bloom_iou', 'macro_f1']):
        for j, label in enumerate(labels):
            values = summary.loc[summary.configuration.eq(label)].set_index('lake').reindex(b2_lakes)[metric]
            ax.bar(x+(j-2.5)*width, values, width, label=label)
        ax.set_xticks(x, [l.replace('_', ' ').title() for l in b2_lakes], rotation=25, ha='right')
        ax.set(title=metric, ylim=(0, 1.05))
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle(f'Loss ablation · {split} · NDCI ≥ 0.10')
    fig.savefig(b2_root/f'{split}_six_configuration_comparison.png', dpi=200)
    plt.close(fig)

display(b2_means.round(4))
print('Validation-selected loss families (not selected on test results):')
display(winners.round(4))

# Export review files, including original summaries and all new plots/histories.
# This is a RESULTS archive, not a restart/checkpoint backup.
stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
b2_zip = Path('/compute/working')/f'BloomWatch_Batch2_BCE_010_results_{stamp}.zip'
review_files = sorted(p for p in b2_root.rglob('*') if p.is_file()
                      and p.suffix.lower() in {'.csv', '.png', '.json', '.txt'})
with zipfile.ZipFile(b2_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
    for path in review_files:
        archive.write(path, arcname=str(path.relative_to(b2_root)))
with zipfile.ZipFile(b2_zip) as archive:
    assert archive.testzip() is None
print('\nBATCH 2 COMPLETE')
print(f'Elapsed: {(time.perf_counter()-b2_started)/60:.1f} minutes')
print(f'Review ZIP: {b2_zip.stat().st_size/1024**2:.1f} MiB')
print('Download and upload this ZIP here before Batch 3:')
display(FileLink(str(b2_zip)))
