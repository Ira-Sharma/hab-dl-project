"""Pooled Check-in 5 tables for the slides: every run with an identical configuration counts, from every replicate
(Claude's REGIMES run, the pilot rerun, our seeds 1-3 and our fresh seeds 4-6). Each H2/H3 run is paired with the
Baseline of the same replicate, lake and seed (so the same hardware), then changes are averaged.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / 'results' / 'runs'
LAKES = ['clear_lake', 'dianchi_lake', 'northern_lake_okeechobee', 'northern_taihu', 'western_lake_erie']
SPLITS = ['per_lake', 'yearwise', 'leave_one_lake_out']
FAMILY = {'per_lake': 'BCE+Dice', 'yearwise': 'BCE+Dice', 'leave_one_lake_out': 'BCE'}
KEYS = ['split', 'lake', 'seed']
ARMKEYS = ['method', 'spatial_lambda', 'condition', 'loss_family', 'encoder', 'geometry', 'pretrained', 'freeze', 'epochs']
SPARSE_LAM = {'per_lake': {'H2': 0.3, 'H3': 1.0}, 'yearwise': {'H2': 1.0, 'H3': 1.0},
              'leave_one_lake_out': {'H2': 0.1, 'H3': 3.0}}   # Claude's REGIMES lambdas (item 6)
# All labels: the Check-in 5 choice = best mean validation macro-F1 over lambda in {0.1, 0.3, 1, 3}, seeds 1-3, base loss of
# the split (LOLO: held-out-lake 2021-24 dev scenes, five-fold mean, one lambda for all folds). Results combine every
# run with exactly this configuration from any batch (decided 2026-11-26, replaces the Batch 2 lambdas of 'option 1').
DENSE_LAM = {'per_lake': {'H2': 0.1, 'H3': 0.3}, 'yearwise': {'H2': 0.3, 'H3': 1.0},
             'leave_one_lake_out': {'H2': 1.0, 'H3': 3.0}}
# Base loss: best validation macro-F1 (Check-in 5, seeds 1-3) for per-lake and yearwise (BCE+Dice). LOLO uses BCE for
# both label budgets (Ira, 2026-11-28): with 0.1% labels BCE wins; with all labels BCE 0.694 vs BCE+Dice 0.696 is a
# tie, so LOLO keeps one loss. Its lambdas come from the BCE grid (best dev: H2 1, H3 3 = the Check-in 4 choice).
DENSE_FAMILY = {'per_lake': 'BCE+Dice', 'yearwise': 'BCE+Dice', 'leave_one_lake_out': 'BCE'}


def family(condition, split):
    return DENSE_FAMILY[split] if condition == 'dense' else FAMILY[split]



def load_runs(path):
    df = pd.read_csv(path)
    df = df.loc[df.cutoff_rule.eq('fixed_0.50')].copy() if 'cutoff_rule' in df else df
    for col, default in [('condition', 'dense'), ('encoder', 'r18'), ('pretrained', True), ('freeze', False),
                         ('patch', 32), ('crops', 8), ('batch', 32)]:
        df[col] = df[col].where(df[col].notna(), default) if col in df else default
    if 'loss_family' not in df:
        df['loss_family'] = df.split.map(FAMILY)
    df['pretrained'] = df.pretrained.astype(str).eq('True')
    df['freeze'] = df.freeze.astype(str).eq('True')
    df['geometry'] = 'p' + df.patch.astype(int).astype(str) + 'c' + df.crops.astype(int).astype(str) + 'b' + df.batch.astype(int).astype(str)
    df['source'] = str(path)
    return df


def stage(name, exclude=(), optional=False):
    paths = [p for w in ('kaggle_outputs', 'hpc_outputs') for p in sorted((ROOT / w).rglob(f'stage_{name}_*/all_runs.csv'))
             if not any(x in str(p) for x in exclude)]
    if not paths and optional:
        return pd.DataFrame(columns=[*KEYS, *ARMKEYS, 'macro_f1', 'bloom_iou', 'source', 'val_macro_f1', 'dev_macro_f1'])
    df = pd.concat([load_runs(p) for p in paths], ignore_index=True)
    return df.drop_duplicates(subset=[*KEYS, *ARMKEYS]).reset_index(drop=True)


def hardware(src):
    src = str(src)
    if 'kaggle' in src or 'replicates' in src:
        return 'Kaggle T4'
    return '2g.48gb' if ('r48' in src or 'r2g_' in src) else '1g.24gb'


def load_all():
    loss = stage('LOSS', exclude=('batch3',))
    sparse = stage('SPARSE_TA')
    seeds = stage('SEEDS')
    claude = load_runs(ROOT / 'replicates' / 'claude_regimes_all_runs.csv')
    pilot = load_runs(ROOT / 'replicates' / 'pilot_all_runs.csv')
    sel = json.loads(next(ROOT.rglob('loss_selection/selection_lambdas.json')).read_text())
    epochs = load_runs(ROOT / 'replicates' / 'claude_epochs_e16_runs.csv')
    seeds22 = stage('SEEDS22', optional=True)  # HPC top-up to 22 seed-runs (2026-11-28)
    return dict(loss=loss, sparse=sparse, seeds=seeds, claude=claude, pilot=pilot, sel=sel, epochs=epochs, seeds22=seeds22)


def arms_frame(D, condition, split):
    """All runs of the three arms for one condition x split, tagged with their replicate."""
    fam = family(condition, split)
    parts = []
    if condition == 'dense':
        lam = DENSE_LAM[split]
        for name, df in (('Ours (seeds 1–3)', D['loss']), ('Ours, extra (HPC)', D['seeds22']), ('Claude (Nov 20)', D['claude']),
                         ('Training-length study (Nov 20)', D['epochs'])):
            x = df.loc[df.condition.eq('dense') & df.split.eq(split) & df.loss_family.eq(fam) & df.epochs.eq(16)]
            if 'pretrained' in x:
                x = x.loc[x.pretrained & ~x.freeze & x.encoder.eq('r18') & x.geometry.eq('p32c8b32')]
            keep = x.method.eq('Baseline') | x.apply(lambda r: r.method in lam and np.isclose(r.spatial_lambda, lam[r.method]), axis=1)
            parts.append(x.loc[keep].assign(replicate=name))
        lam_txt = {m: [v] for m, v in lam.items()}
    else:
        lam = SPARSE_LAM[split]
        lam_txt = {m: [v] for m, v in lam.items()}
        for name, df in (('Claude (Nov 20)', D['claude']), ('Pilot rerun', D['pilot']),
                         ('Ours (seeds 1–3)', D['sparse']), ('Ours (seeds 4–6)', D['seeds']), ('Ours, extra (HPC)', D['seeds22'])):
            x = df.loc[df.condition.eq('sparse0.001') & df.split.eq(split) & df.loss_family.eq(fam) & df.epochs.eq(16)]
            if 'pretrained' in x:
                x = x.loc[x.pretrained & ~x.freeze & x.encoder.eq('r18') & x.geometry.eq('p32c8b32')]
            keep = x.method.eq('Baseline') | x.apply(lambda r: r.method in lam and np.isclose(r.spatial_lambda, lam[r.method]), axis=1)
            parts.append(x.loc[keep].assign(replicate=name))
    out = pd.concat(parts, ignore_index=True)
    out = out.loc[out.method.isin(['Baseline', 'H2', 'H3'])]
    out = out.drop_duplicates(['replicate', 'split', 'lake', 'seed', 'method'])
    # a seed-run counts only when all three arms exist for that replicate, lake and seed
    full = out.groupby(['replicate', 'lake', 'seed']).method.transform('nunique').eq(3)
    out = out.loc[full]
    # ... and a seed-run counts only with all five lakes, so every seed-run is a true five-lake average
    five = out.groupby(['replicate', 'seed']).lake.transform('nunique').eq(len(LAKES))
    return out.loc[five], lam_txt


def paired_changes(df):
    rows = []
    for m in ('H2', 'H3'):
        a = df.loc[df.method.eq(m)].set_index(['replicate', 'lake', 'seed'])
        b = df.loc[df.method.eq('Baseline')].set_index(['replicate', 'lake', 'seed'])
        d = (a[['macro_f1', 'bloom_iou']] - b[['macro_f1', 'bloom_iou']]).dropna().reset_index()
        d['method'] = m
        d['same_hw'] = [hardware(x) == hardware(y) for x, y in zip(a.loc[d.set_index(['replicate', 'lake', 'seed']).index, 'source'],
                                                                   b.loc[d.set_index(['replicate', 'lake', 'seed']).index, 'source'])]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def sign_flip_p(d, one_sided=False):
    import itertools
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    signs = (np.array(list(itertools.product((1, -1), repeat=len(d)))) if len(d) <= 18
             else np.random.default_rng(0).choice((-1, 1), size=(200000, len(d))))
    flipped = (signs * np.abs(d)).mean(axis=1)
    return float((flipped >= d.mean() - 1e-12).mean() if one_sided else (np.abs(flipped) >= abs(d.mean()) - 1e-12).mean())


def seed_text(df):
    parts = []
    for rep, g in df.groupby('replicate', sort=False):
        s = sorted(g.seed.unique())
        parts.append(f"{rep.split(' (')[0]} {compact(s)}")
    return ' · '.join(parts)


def compact(seeds):
    seeds = sorted(int(s) for s in seeds); out, i = [], 0
    while i < len(seeds):
        j = i
        while j + 1 < len(seeds) and seeds[j + 1] == seeds[j] + 1:
            j += 1
        out.append(f'{seeds[i]}–{seeds[j]}' if j - i >= 2 else ', '.join(map(str, seeds[i:j + 1])))
        i = j + 1
    return ', '.join(out)


def split_summary(D, condition, split):
    df, lam = arms_frame(D, condition, split)
    ch = paired_changes(df)
    lake_tab = df.groupby(['lake', 'method'])[['macro_f1', 'bloom_iou']].mean().unstack('method')
    n_runs = df.loc[df.method.eq('Baseline')].groupby('lake').size()
    lake_chg = ch.groupby(['lake', 'method'])[['macro_f1', 'bloom_iou']].mean().unstack('method')
    # one value per replicate x seed: the change averaged over the lakes of that seed-run
    per_run = ch.groupby(['method', 'replicate', 'seed']).macro_f1.mean()
    overall = {}
    for m in ('H2', 'H3'):
        r = per_run.loc[m]
        overall[m] = dict(delta=r.mean(), delta_iou=ch.loc[ch.method.eq(m)].groupby(['replicate', 'seed']).bloom_iou.mean().mean(),
                          runs=len(r), better=int((r > 0).sum()), p=sign_flip_p(r.values),
                          lakes_better=int((lake_chg[('macro_f1', m)] > 0).sum()),
                          mixed_hw=int((~ch.loc[ch.method.eq(m), 'same_hw']).sum()))
    avg = {}
    for m in ('Baseline', 'H2', 'H3'):   # mean and SD over seed-runs of the five-lake average
        g = df.loc[df.method.eq(m)].groupby(['replicate', 'seed'])[['macro_f1', 'bloom_iou']].mean()
        avg[m] = dict(f1=g.macro_f1.mean(), f1_sd=g.macro_f1.std(), iou=g.bloom_iou.mean(), iou_sd=g.bloom_iou.std(), n=len(g))
    for m in ('H2', 'H3'):
        r = ch.loc[ch.method.eq(m)].groupby(['replicate', 'seed'])[['macro_f1', 'bloom_iou']].mean()
        overall[m].update(delta_sd=r.macro_f1.std(), delta_iou_sd=r.bloom_iou.std(), p_iou=sign_flip_p(r.bloom_iou.values),
                          better_iou=int((r.bloom_iou > 0).sum()))
    lake_sd = df.groupby(['lake', 'method'])[['macro_f1', 'bloom_iou']].std().unstack('method')
    return dict(df=df, lam=lam, lake_tab=lake_tab, lake_sd=lake_sd, lake_chg=lake_chg, n_runs=n_runs, overall=overall, avg=avg,
                seeds=seed_text(df.loc[df.method.eq('Baseline')]))


if __name__ == '__main__':
    D = load_all()
    for cond in ('dense', 'sparse0.001'):
        for s in SPLITS:
            r = split_summary(D, cond, s)
            print(f'\n== {cond} {s} · λ {r["lam"]} · seeds: {r["seeds"]} · runs/lake {r["n_runs"].to_dict()}')
            print({k: f"F1 {v['f1']:.3f}±{v['f1_sd']:.3f} IoU {v['iou']:.3f}±{v['iou_sd']:.3f} n{v['n']}" for k, v in r['avg'].items()})
            for m, o in r['overall'].items():
                print(f"  {m}: Δ {100*o['delta']:+.2f}±{100*o['delta_sd']:.1f} pp (IoU {100*o['delta_iou']:+.2f}±{100*o['delta_iou_sd']:.1f}, p {o['p_iou']:.3f}) · seed-runs better {o['better']}/{o['runs']} · lakes better {o['lakes_better']}/5 · p {o['p']:.3f} · mixed-hw pairs {o['mixed_hw']}")


# ------------------------------------------------------------------ ablation tables (mean ± SD over seeds)
def batch3_l1():
    paths = sorted((ROOT / 'hpc_outputs' / 'batch3').glob('*loss_l1*/stage_*/all_runs.csv'))
    df = pd.concat([load_runs(p) for p in paths], ignore_index=True)
    df['gpu'] = [('T4' if 'kaggle_t4' in s else hardware(s)) for s in df.source]
    return df.drop_duplicates(subset=[*KEYS, *ARMKEYS, 'gpu'])


def msd(df, col='macro_f1'):
    """mean and SD over seeds of the five-lake average (a seed counts only with all five lakes)."""
    g = df.groupby('seed').agg(v=(col, 'mean'), n=('lake', 'nunique'))
    g = g.loc[g.n.eq(5)].v
    return g.mean(), g.std(), len(g)


def cell(df):
    f, fs, n = msd(df); i, is_, _ = msd(df, 'bloom_iou'); v = msd(df, 'val_macro_f1')[0]
    return dict(f1=f, f1_sd=fs, iou=i, iou_sd=is_, n=n, val=v)


def at_lambda(df, lam_by_lake):
    return df.loc[[np.isclose(l_, lam_by_lake[k]) for l_, k in zip(df.spatial_lambda, df.lake)]]


def loss_ablation_dense(D):
    loss, sel = D['loss'], D['sel']
    l1 = batch3_l1()
    sel1 = json.loads(next(ROOT.rglob('l1_selection/selection_lambdas_L1.json')).read_text())
    out = {}
    for s in SPLITS:
        fam = FAMILY[s]; x = loss.loc[loss.condition.eq('dense') & loss.split.eq(s)]
        rows = {}
        for l in ('L1', 'BCE', 'Dice', 'BCE+Dice'):
            rows[f'{l}'] = cell(x.loc[x.method.eq('Baseline') & x.loss_family.eq(l)])
        for m in ('H2', 'H3'):
            lam = sel[f'{s}/{fam}/{m}']['lambda_by_lake']
            rows[f'{fam} + {m}'] = dict(cell(at_lambda(x.loc[x.method.eq(m) & x.loss_family.eq(fam)], lam)), lam=lam)
        y = l1.loc[l1.split.eq(s)]
        for m in ('H2', 'H3'):
            lam = sel1[f'{s}/L1/{m}']['lambda_by_lake']
            rows[f'L1 + {m}'] = dict(cell(at_lambda(y.loc[y.method.eq(m)], lam)), lam=lam)
        out[s] = rows
    return out


def weight_ablation_dense(D):
    loss, sel = D['loss'], D['sel']
    l1 = batch3_l1()
    sel1 = json.loads(next(ROOT.rglob('l1_selection/selection_lambdas_L1.json')).read_text())
    rows = []
    for s in SPLITS:
        for base, src, selj in ((FAMILY[s], loss.loc[loss.condition.eq('dense') & loss.split.eq(s) & loss.loss_family.eq(FAMILY[s])], sel),
                                ('L1', l1.loc[l1.split.eq(s)], sel1)):
            for m in ('H2', 'H3'):
                g = src.loc[src.method.eq(m)]
                lam = selj[f'{s}/{base}/{m}']['lambda_by_lake']
                r = dict(split=s, arm=m, base=base, lam=lam,
                         grid={l_: cell(g.loc[np.isclose(g.spatial_lambda, l_)]) for l_ in (0.1, 0.3, 1.0, 3.0)},
                         chosen=cell(at_lambda(g, lam)))
                rows.append(r)
    return rows


def loss_ablation_sparse(D):
    sp = D['sparse']
    sp = sp.loc[sp.condition.eq('sparse0.001') & sp.pretrained & ~sp.freeze & sp.epochs.eq(16) & sp.encoder.eq('r18')
                & sp.geometry.eq('p32c8b32')]
    out = {}
    for s in SPLITS:
        x = sp.loc[sp.split.eq(s)]
        rows = {}
        for l in ('L1', 'BCE', 'Dice', 'BCE+Dice'):
            for m in ('Baseline', 'H2', 'H3'):
                g = x.loc[x.loss_family.eq(l) & x.method.eq(m)]
                if m != 'Baseline':
                    g = g.loc[np.isclose(g.spatial_lambda, SPARSE_LAM[s][m])]
                rows[(l, m)] = cell(g)
        out[s] = rows
    return out


# ------------------------------------------------------------------ 95% confidence intervals and combined cells
def t_ci(vals):
    """mean, 95% CI (Student t over seed-runs), n."""
    from scipy import stats
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    n = len(v)
    if n < 2:
        return dict(mean=v.mean() if n else np.nan, lo=np.nan, hi=np.nan, n=n)
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(mean=v.mean(), lo=v.mean() - half, hi=v.mean() + half, n=n)


def change_ci(D, condition, split):
    df, _ = arms_frame(D, condition, split)
    ch = paired_changes(df)
    out = {}
    for m in ('H2', 'H3'):
        r = ch.loc[ch.method.eq(m)].groupby(['replicate', 'seed'])[['macro_f1', 'bloom_iou']].mean()
        out[m] = dict(f1=t_ci(r.macro_f1), iou=t_ci(r.bloom_iou))
    return out


def _cell_pairs(df, c, lam):
    g = df.loc[df.split.eq(c['split']) & df.lake.eq(c['lake']) & df.loss_family.eq(c['loss'])]
    hw = g.source.map(hardware) if 'gpu' not in g else g.gpu
    g = g.assign(hw=hw.values)
    a = g.loc[g.method.eq(c['method']) & np.isclose(g.spatial_lambda, lam)].drop_duplicates(['seed', 'hw']).set_index(['seed', 'hw'])
    b = g.loc[g.method.eq('Baseline')].drop_duplicates(['seed', 'hw']).set_index(['seed', 'hw'])
    return (a[['macro_f1', 'bloom_iou']] - b[['macro_f1', 'bloom_iou']]).dropna().reset_index()


def confirm_cells(D):
    """The 10 single-lake cells, combined over every seed run at their original λ (seeds 1-3 + 4-11) and at the
    other λ values (the HPC sweep, seeds 4-11). Each change is paired within the same run set and GPU type."""
    pre = json.loads((ROOT / 'confirm' / 'preregistration_confirm.json').read_text())
    sp = D['sparse']
    sp = sp.loc[sp.condition.eq('sparse0.001') & sp.pretrained & ~sp.freeze & sp.epochs.eq(16)]
    conf = stage('CONFIRM', exclude=('CONFIRM_LAMBDA',))
    paths = sorted((ROOT / 'hpc_outputs' / 'batch3').glob('*conf_lam*/stage_CONFIRM_LAMBDA_resume/all_runs.csv'))
    lamb = pd.concat([load_runs(x) for x in paths], ignore_index=True)
    lamb = lamb.assign(gpu=lamb.source.map(hardware)).drop_duplicates(subset=[*KEYS, *ARMKEYS, 'gpu'])
    rows = []
    for c in pre['cells']:
        name = f"{c['lake']}|{c['split']}|{c['loss']}|{c['method']}"
        for lam in (0.1, 0.3, 1.0, 3.0):
            if np.isclose(lam, c['spatial_lambda']):
                d = pd.concat([_cell_pairs(sp, c, lam), _cell_pairs(conf, c, lam)], ignore_index=True)
            else:
                d = _cell_pairs(lamb, c, lam)
            f = t_ci(d.macro_f1) if len(d) else dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
            rows.append(dict(cell=name, split=c['split'], lake=c['lake'], loss=c['loss'], method=c['method'], lam=lam,
                             original=bool(np.isclose(lam, c['spatial_lambda'])), delta=f['mean'], lo=f['lo'], hi=f['hi'],
                             n=f['n'], seeds=compact(d.seed.unique()) if len(d) else '',
                             p=sign_flip_p(d.macro_f1.values, one_sided=True) if len(d) else np.nan,
                             iou=d.bloom_iou.mean() if len(d) else np.nan))
    return pd.DataFrame(rows)
