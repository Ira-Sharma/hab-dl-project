"""Every figure of the final BloomWatch deck, computed on CPU from the saved result tables in ../results
(run tables through pooled.py, analysis CSVs, and the error-map predictions of one test scene per lake).

  python -m bloomwatch.figures          # from full_progress/: writes every figure to full_progress/figures/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
ANALYSIS = RESULTS / 'analysis'
sys.path.insert(0, str(HERE))
import pooled as P  # noqa: E402

FIG = HERE.parent / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
LAKES = P.LAKES
LAKE = {'clear_lake': 'Clear Lake', 'dianchi_lake': 'Dianchi', 'northern_lake_okeechobee': 'N. Okeechobee',
        'northern_taihu': 'N. Taihu', 'western_lake_erie': 'W. Erie'}
SPL = {'per_lake': 'Per-lake', 'yearwise': 'Yearwise', 'leave_one_lake_out': 'LOLO'}
COND = {'dense': 'All labels', 'sparse0.001': '0.1% labels'}
ARM = {'Baseline': '#8A94A6', 'H2': '#2B7BBA', 'H3': '#E07B39'}
SPLIT_COL = {'per_lake': '#0B4F6C', 'yearwise': '#2B7BBA', 'leave_one_lake_out': '#9DC3E6'}
LAKE_COL = {'clear_lake': '#0B4F6C', 'dianchi_lake': '#E07B39', 'northern_lake_okeechobee': '#009E73',
            'northern_taihu': '#CC79A7', 'western_lake_erie': '#8A94A6'}
INK, MUTED, GRID = '#111111', '#475569', '#E2E8F0'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#94A3B8', 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
D = P.load_all()
SUM = {(c, s): P.split_summary(D, c, s) for c in COND for s in P.SPLITS}
CI = {(c, s): P.change_ci(D, c, s) for c in COND for s in P.SPLITS}


def save(fig, name):
    out = FIG / f'{name}.png'
    fig.savefig(out); plt.close(fig)
    return out


def arm_label(c, s, m):
    fam = P.family(c, s)
    return f'Baseline ({fam})' if m == 'Baseline' else f"{fam} + {m} (λ {SUM[(c, s)]['lam'][m][0]:g})"


# ------------------------------------------------------------------ H1 on five lakes
def fig_h1():
    df = pd.read_csv(ANALYSIS / 'h1_scenes.csv')
    e = df.loc[(df.bloom > 0) & (df.bloom < df.usable) & (df.pairs > 0)]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for lake in LAKES:
        d = e.loc[e.lake.eq(lake)]
        ax.scatter(d.d_shuffled, d.d_obs, s=12, alpha=0.6, color=LAKE_COL[lake], label=LAKE[lake], linewidths=0)
    ax.plot([0, 0.52], [0, 0.52], ls='--', color='#64748B', lw=1.2)
    ax.text(0.30, 0.34, 'no spatial structure\n(observed = shuffled)', rotation=40, color='#64748B', fontsize=11,
            ha='center')
    ax.set_xlim(0, 0.52); ax.set_ylim(0, 0.52)
    ax.set_xlabel('Neighbours disagree after shuffling the labels')
    ax.set_ylabel('Neighbours disagree in the real label map')
    ax.legend(frameon=False, fontsize=11, loc='upper left', markerscale=2)
    ax.grid(color=GRID)
    lower = int((e.d_obs < e.d_shuffled).sum())
    stats = dict(n=len(e), lower=lower, obs=e.d_obs.median(), shuf=e.d_shuffled.median())
    return save(fig, 'h1_five_lakes'), stats


# ------------------------------------------------------------------ learning from the labels (controls)
def fig_learning():
    ref = pd.read_csv(ANALYSIS / 'reference_methods.csv').set_index(['method', 'split'])
    ta = pd.read_csv(ANALYSIS / 'sparse_ta_arm_means.csv')
    ta = ta.loc[ta.method.eq('Baseline')]

    def ta_val(cond, split, pretrained=True, freeze=False, epochs=16):
        fam = P.FAMILY[split]
        r = ta.loc[ta.condition.eq(cond) & ta.split.eq(split) & ta.loss_family.eq(fam) &
                   ta.pretrained.eq(pretrained) & ta.freeze.eq(freeze) & ta.epochs.eq(epochs)]
        return float(r.macro_f1_mean.iloc[0]) if len(r) else np.nan

    rows = [('All-water map (no labels)', {s: ref.loc[('AllWater', s), 'macro_f1'] for s in P.SPLITS}),
            ('All-bloom map (no labels)', {s: ref.loc[('AllBloom', s), 'macro_f1'] for s in P.SPLITS}),
            ('Pretrained U-Net, no training\n(ImageNet encoder, random decoder)', {s: ta_val('dense', s, epochs=0) for s in P.SPLITS}),
            ('Frozen ImageNet encoder\n(only the decoder learns)', {s: ta_val('sparse0.001', s, freeze=True) for s in P.SPLITS}),
            ('Fine-tuned on our labels\n(whole network learns)', {s: ta_val('sparse0.001', s) for s in P.SPLITS})]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    y = np.arange(len(rows))[::-1]
    for k, s in enumerate(P.SPLITS):
        v = [r[1][s] for r in rows]
        ax.barh(y + (1 - k) * 0.26, v, 0.24, color=SPLIT_COL[s], label=SPL[s], zorder=3)
        for yy, vv, (name, _) in zip(y + (1 - k) * 0.26, v, rows):
            ax.text(vv + 0.008, yy, f'{vv:.2f}', va='center', fontsize=10.5,
                    fontweight='bold' if name.startswith('Fine-tuned') else 'normal')
    ax.set_yticks(y, [r[0] for r in rows], fontsize=12.5)
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith('Fine-tuned'):
            lab.set_fontweight('bold')
    ax.set_xlim(0, 0.95); ax.set_xlabel('Test macro-F1 (0.1% labels, mean of seeds 1–3)')
    ax.grid(axis='x', color=GRID, zorder=0)
    ax.legend(frameon=False, ncol=3, loc='lower right', fontsize=12, bbox_to_anchor=(1.0, 1.0))
    return save(fig, 'learning_controls'), rows


# ------------------------------------------------------------------ how many labels are enough (coreset)
def fig_coreset():
    ta = pd.read_csv(ANALYSIS / 'sparse_ta_arm_means.csv')
    ta = ta.loc[ta.method.eq('Baseline') & ta.pretrained.eq(True) & ta.freeze.eq(False) & ta.epochs.eq(16)]
    fr = [('sparse0.0001', 0.01), ('sparse0.001', 0.1), ('sparse0.01', 1), ('sparse0.1', 10), ('dense', 100)]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    out = {}
    for s in P.SPLITS:
        v, e = [], []
        for cond, _ in fr:
            r = ta.loc[ta.condition.eq(cond) & ta.split.eq(s) & ta.loss_family.eq(P.FAMILY[s])]
            v.append(float(r.macro_f1_mean.iloc[0])); e.append(float(r.macro_f1_std.iloc[0]))
        x = [f for _, f in fr]
        ax.errorbar(x, v, yerr=e, marker='o', ms=7, lw=2, capsize=3, color=SPLIT_COL[s], label=SPL[s])
        out[s] = v
    ax.axvline(0.1, color='#64748B', ls='--', lw=1)
    ax.text(0.11, 0.645, '0.1% of\nwater pixels', color=MUTED, fontsize=11)
    ax.set_xscale('log'); ax.set_xticks([0.01, 0.1, 1, 10, 100], ['0.01%', '0.1%', '1%', '10%', 'all'])
    ax.set_xlabel('Labelled share of training water pixels'); ax.set_ylabel('Test macro-F1 (Baseline, seeds 1–3)')
    ax.set_ylim(0.62, 0.86); ax.grid(color=GRID)
    ax.legend(frameon=False, loc='lower right')
    return save(fig, 'coreset'), out


# ------------------------------------------------------------------ choosing the Baseline loss (validation)
def loss_table():
    loss = D['loss']; sp = D['sparse']
    sp = sp.loc[sp.pretrained & ~sp.freeze & sp.encoder.eq('r18') & sp.geometry.eq('p32c8b32') & sp.epochs.eq(16)]
    rows = []
    for cond, src in (('dense', loss), ('sparse0.001', sp)):
        for s in P.SPLITS:
            col = 'dev_macro_f1' if s == 'leave_one_lake_out' else 'val_macro_f1'
            vals = {}
            for l_ in ('L1', 'BCE', 'Dice', 'BCE+Dice'):
                g = src.loc[src.condition.eq(cond) & src.split.eq(s) & src.loss_family.eq(l_) & src.method.eq('Baseline')]
                vals[l_] = P.msd(g, col)
            best = max(vals, key=lambda k: vals[k][0])
            # the loss used = best validation loss, except all-labels LOLO: BCE 0.694 vs BCE+Dice 0.696 (a tie), BCE kept
            assert best == P.family(cond, s) or (cond, s) == ('dense', 'leave_one_lake_out'), (cond, s, best)
            rows.append((cond, s, vals, best))
    return rows


def lambda_table():
    """All-labels lambda grid (seeds 1-3) for the base loss actually used; best validation = chosen."""
    loss = D['loss']; rows = []
    for s in P.SPLITS:
        col = 'dev_macro_f1' if s == 'leave_one_lake_out' else 'val_macro_f1'
        fam = P.family('dense', s)
        src = loss.loc[loss.condition.eq('dense') & loss.split.eq(s) & loss.loss_family.eq(fam)]
        for m in ('H2', 'H3'):
            g = src.loc[src.method.eq(m)]
            vals = {l_: P.msd(g.loc[np.isclose(g.spatial_lambda, l_)], col) for l_ in (0.1, 0.3, 1.0, 3.0)}
            best = max(vals, key=lambda k: (round(vals[k][0], 9), -k))
            assert np.isclose(best, P.DENSE_LAM[s][m]), (s, m, best)
            rows.append((s, m, fam, vals, best))
    return rows


# ------------------------------------------------------------------ five-lake dot plots, 2 x 3
def fig_dots():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.6))
    for r, c in enumerate(COND):
        for k, s in enumerate(P.SPLITS):
            ax = axes[r][k]
            df, lam = P.arms_frame(D, c, s)
            runs = df.groupby(['method', 'replicate', 'seed']).macro_f1.mean()
            arms = ['Baseline', 'H2', 'H3']
            means = {m: runs.loc[m].mean() for m in arms}
            best = max(arms, key=means.get)
            for i, m in enumerate(arms):
                v = runs.loc[m].values
                ax.scatter(i + rng.uniform(-0.13, 0.13, v.size), v, s=22, color=ARM[m], alpha=0.5, linewidths=0, zorder=3)
                ax.errorbar(i + 0.28, v.mean(), yerr=v.std(ddof=1) if v.size > 1 else 0, fmt='o', color=INK, ms=6,
                            capsize=4, lw=1.4, zorder=4)
                ax.annotate(f'{v.mean():.3f}', (i + 0.28, v.mean() + (v.std(ddof=1) if v.size > 1 else 0)),
                            xytext=(0, 4), textcoords='offset points', ha='center', fontsize=11.5,
                            fontweight='bold' if m == best else 'normal')
            q = CI[(c, s)]
            labs = ['Baseline']
            for m in ('H2', 'H3'):
                cc = q[m]['f1']; sig = '*' if cc['lo'] > 0 or cc['hi'] < 0 else ''
                labs.append(f"+{m} (λ {lam[m][0]:g})\nΔ {100 * cc['mean']:+.1f}{sig}")
            ax.set_xticks(range(3), labs, fontsize=11.5)
            ax.set_xlim(-0.5, 2.6)
            lo, hi = runs.min(), runs.max(); pad = (hi - lo) * 0.15
            ax.set_ylim(lo - pad, hi + pad * 1.8)
            n = runs.loc['Baseline'].size
            ax.set_title(f'{COND[c]} · {SPL[s]} · {P.family(c, s)} · {n} seed-runs', fontsize=13.5, fontweight='bold')
            ax.grid(axis='y', color=GRID, zorder=0); ax.tick_params(axis='y', labelsize=11)
            if k == 0:
                ax.set_ylabel('Test macro-F1')
    fig.tight_layout(h_pad=2.2)
    return save(fig, 'dots_five_lake')


# ------------------------------------------------------------------ per-lake table data
def lake_table():
    out = {}
    for c in COND:
        for s in P.SPLITS:
            df, lam = P.arms_frame(D, c, s)
            ch = P.paired_changes(df)
            for m in ('H2', 'H3'):
                for lake in LAKES:
                    t = P.t_ci(100 * ch.loc[ch.method.eq(m) & ch.lake.eq(lake), 'macro_f1'])
                    out[(c, s, m, lake)] = t
                cc = CI[(c, s)][m]['f1']
                out[(c, s, m, 'avg')] = {k: (100 * v if k != 'n' else v) for k, v in cc.items()}
    return out


# ------------------------------------------------------------------ error maps: reference / baseline / best arm
COLORS = {'ignored': (203, 213, 225), 'tn': (248, 250, 252), 'fp': (228, 87, 46), 'fn': (106, 61, 160),
          'tp': (18, 135, 111)}
LEGEND = [('True positive (TP)', 'tp'), ('False positive (FP)', 'fp'), ('False negative (FN)', 'fn'),
          ('True negative (TN)', 'tn'), ('Not water (excluded)', 'ignored')]


def error_image(pred, ref, usable):
    img = np.empty((*ref.shape, 3), np.uint8); img[:] = COLORS['ignored']
    img[usable & ~pred & ~ref] = COLORS['tn']; img[usable & pred & ~ref] = COLORS['fp']
    img[usable & ~pred & ref] = COLORS['fn']; img[usable & pred & ref] = COLORS['tp']
    return img


def best_arm(c, s, lake):
    df, _ = P.arms_frame(D, c, s)
    d = df.loc[df.lake.eq(lake)]
    return max(('H2', 'H3'), key=lambda m: d.loc[d.method.eq(m), 'macro_f1'].mean())


def pred_folder(c, s, lake):
    """Error-map predictions (seed 1, the loss and lambdas the results use; all-labels LOLO = BCE, lambda 1 / 3)."""
    return RESULTS / 'errormap_preds' / c / s / lake, True


def fig_errormaps(c):
    """Reference / Baseline / best spatial arm per lake; one scene per lake. Drawn at slide scale (19.2 x 9.45 in), so
    font sizes are slide points. Split groups are separated by a gap; under each map: F1 (macro) and bloom IoU of that
    scene. Arm labels (loss, λ) are read from the models' own run files, so stale predictions are labelled truthfully."""
    from matplotlib.patches import Patch
    FW, FH = 19.2, 9.45
    left, gap, top_h, head_h, txt_h, leg_h = 0.42, 0.5, 0.42, 0.3, 0.3, 0.42
    pw = (FW - left - 2 * gap) / 9
    ph = (FH - top_h - head_h - leg_h - 5 * txt_h) / 5
    fig = plt.figure(figsize=(FW, FH))
    cols = ['Reference', 'Baseline', 'Best spatial arm']
    stale = []
    for k, s in enumerate(P.SPLITS):
        x_group = left + k * (3 * pw + gap)
        fam = None
        for r, lake in enumerate(LAKES):
            folder, current = pred_folder(c, s, lake)
            if not current:
                stale.append((s, lake))
            arm = best_arm(c, s, lake)
            assets = np.load(folder / 'case_assets.npz')

            def balance(n):
                u = assets[f'{n}__usable'].astype(bool); rr = assets[f'{n}__ref'].astype(bool) & u
                return min(int(rr.sum()), int(u.sum() - rr.sum()))
            scene = max({x.split('__')[0] for x in assets.files}, key=balance)
            ref, usable = assets[f'{scene}__ref'].astype(bool), assets[f'{scene}__usable'].astype(bool)
            rr_, cc_ = np.where(usable)
            box = (slice(max(rr_.min() - 4, 0), rr_.max() + 5), slice(max(cc_.min() - 4, 0), cc_.max() + 5))
            ref, usable = ref[box], usable[box]
            imgs, notes, tag = [error_image(ref, ref, usable)], [''], ''
            for a in ('Baseline', arm):
                pr = np.load(folder / f'{a}.npz')[scene][box] >= 128
                imgs.append(error_image(pr, ref, usable))
                sc = pd.read_csv(folder / f'{a}_scenes.csv').query("cutoff_rule == 'fixed_0.50'")
                row = sc.loc[sc.filename.str.removesuffix('.tif').eq(scene)].iloc[0]
                notes.append(f"F1 {row.macro_f1:.2f}  ·  IoU {row.bloom_iou:.2f}")
                fam = row['loss']
                if a != 'Baseline':
                    tag = f"{arm} (λ {row.spatial_lambda:g})"
            y = FH - top_h - head_h - (r + 1) * (ph + txt_h) + txt_h
            for j in range(3):
                ax = fig.add_axes([(x_group + j * pw + 0.04) / FW, y / FH, (pw - 0.08) / FW, ph / FH])
                ax.imshow(imgs[j], interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
                ax.set_anchor('S')
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                xc = (x_group + (j + 0.5) * pw) / FW
                if notes[j]:
                    fig.text(xc, (y - 0.05) / FH, notes[j], ha='center', va='top', fontsize=13, color=INK)
                if j == 2:
                    ax.text(0.98, 0.98, tag, transform=ax.transAxes, ha='right', va='top', fontsize=12,
                            fontweight='bold', color=INK, bbox=dict(facecolor='white', alpha=0.9, lw=0, pad=1.5))
                if r == 0:
                    fig.text(xc, (FH - top_h - head_h * 0.45) / FH, cols[j], ha='center', va='center', fontsize=14,
                             fontweight='bold', color=INK)
            if k == 0:
                fig.text(0.2 / FW, (y + ph / 2) / FH, LAKE[lake], rotation=90, ha='center', va='center', fontsize=15,
                         fontweight='bold', color=INK)
        xm = (x_group + 1.5 * pw) / FW
        fig.text(xm, (FH - top_h * 0.5) / FH, f'{SPL[s]} · {fam}', ha='center', va='center', fontsize=18,
                 fontweight='bold', color=INK)
        if k:
            xd = (x_group - gap / 2) / FW
            fig.add_artist(plt.Line2D([xd, xd], [leg_h / FH, (FH - 0.08) / FH], color='#CBD5E1', lw=1.5))
    handles = [Patch(facecolor=np.array(COLORS[k_]) / 255, edgecolor='#94A3B8', label=l_) for l_, k_ in LEGEND]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 0.0))
    out = FIG / f'errormaps_{c}.png'
    fig.savefig(out, dpi=200); plt.close(fig)
    return out, stale


# ------------------------------------------------------------------ preprocessing steps + crop sampling
def fig_preproc():
    """Five panels on one scene: true colour, SCL water, NDCI label, crops with all labels (anchor = random water
    pixel), crops with 0.1% labels (anchor = a labelled pixel). Same sampler rules as RandomWaterCrops."""
    from matplotlib.patches import Rectangle
    folder = RESULTS / 'errormap_preds' / 'sparse0.001' / 'yearwise' / 'clear_lake'
    a = np.load(folder / 'case_assets.npz')
    names = sorted({x.split('__')[0] for x in a.files})

    def balance(n):
        u = a[f'{n}__usable'].astype(bool); rr = a[f'{n}__ref'].astype(bool) & u
        return min(int(rr.sum()), int(u.sum() - rr.sum()))
    n = max(names, key=balance)
    rgb, usable, ref = a[f'{n}__rgb'].astype(float), a[f'{n}__usable'].astype(bool), a[f'{n}__ref'].astype(bool)
    rr_, cc_ = np.where(usable)
    box = (slice(max(rr_.min() - 6, 0), rr_.max() + 7), slice(max(cc_.min() - 6, 0), cc_.max() + 7))
    rgb, usable, ref = rgb[:, box[0], box[1]], usable[box], ref[box]
    ok = (rgb > 0) & (rgb < 65535)
    lo, hi = np.percentile(rgb[ok], [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)
    grey = np.array([0.80, 0.84, 0.88]); waterc = np.array([43, 123, 186]) / 255
    water = np.where(usable[..., None], waterc, grey)
    lab = error_image(ref, ref, usable)
    h, w = usable.shape
    rng = np.random.default_rng(3)
    water_ids = np.flatnonzero(usable)
    labelled = np.zeros(usable.size, bool)
    labelled[rng.choice(water_ids, max(1, int(round(0.001 * water_ids.size))), replace=False)] = True
    labelled = labelled.reshape(usable.shape)

    def crops(anchors):
        out = []
        for c in rng.choice(anchors, 8, replace=False):
            cy, cx = divmod(int(c), w)
            out.append((int(np.clip(cx - 16, 0, w - 32)), int(np.clip(cy - 16, 0, h - 32))))
        return out
    dense_boxes = crops(water_ids)
    sparse_boxes = crops(np.flatnonzero(labelled))
    faint = np.where(usable[..., None], np.array([0.93, 0.95, 0.97]), grey)
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.2))
    panels = [(rgb, '1. Sentinel-2 scene'), (water, '2. Water: SCL = 6'), (lab, '3. Label: NDCI ≥ 0.10'),
              (lab, '4. Crops, all labels'), (faint, '5. Crops, 0.1% labels')]
    for k, (ax, (im, t)) in enumerate(zip(axes, panels)):
        ax.imshow(im, interpolation='nearest'); ax.set_title(t, fontsize=15, fontweight='bold'); ax.axis('off')
    for x, y in dense_boxes:
        axes[3].add_patch(Rectangle((x, y), 32, 32, fill=False, ec='#E07B39', lw=2))
    yy, xx = np.where(labelled)
    pos = ref[labelled]
    axes[4].scatter(xx[pos], yy[pos], s=14, c='#12876F', zorder=3)
    axes[4].scatter(xx[~pos], yy[~pos], s=14, c='#2B7BBA', zorder=3)
    for x, y in sparse_boxes:
        axes[4].add_patch(Rectangle((x, y), 32, 32, fill=False, ec='#E07B39', lw=2))
    fig.tight_layout(w_pad=0.6)
    return save(fig, 'preprocessing'), n


# ------------------------------------------------------------------ data analysis: yearly cycle of the bloom share
def scene_table():
    d = pd.read_csv(ANALYSIS / 'h1_scenes.csv')
    d['date'] = pd.to_datetime(d.filename.str.extract(r'_(20\d{6})_')[0])
    d['pct'] = 100 * d.bloom / d.usable
    return d


def fig_seasonal():
    """Left: candidate-bloom share of water for every scene, 2021-2025. Right: median by calendar month.
    Also returns per-lake stats (median share, peak month, R² of one yearly sine)."""
    d = scene_table(); d['month'] = d.date.dt.month
    stats = {}
    fig, axes = plt.subplots(5, 2, figsize=(19.2, 7.6), sharey=True,
                             gridspec_kw={'width_ratios': [2.6, 1], 'wspace': 0.06, 'hspace': 0.28})
    for r, lake in enumerate(LAKES):
        g = d.loc[d.lake.eq(lake)].sort_values('date')
        col = LAKE_COL[lake] if lake != 'western_lake_erie' else '#5B6B82'
        ax = axes[r][0]
        for y in range(2021, 2026):
            ax.axvspan(pd.Timestamp(f'{y}-06-01'), pd.Timestamp(f'{y}-10-01'), color='#FEF3C7', lw=0, zorder=0)
        ax.plot(g.date, g.pct, '-', color=col, lw=1.2, alpha=0.55, zorder=2)
        ax.plot(g.date, g.pct, 'o', color=col, ms=3.5, zorder=3)
        ax.set_xlim(pd.Timestamp('2021-01-01'), pd.Timestamp('2025-12-31'))
        ax.set_ylim(-5, 105); ax.set_yticks([0, 50, 100]); ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_ylabel(LAKE[lake], fontsize=14, fontweight='bold', rotation=0, ha='right', va='center', labelpad=8)
        if r < 4:
            ax.tick_params(labelbottom=False)
        m = g.groupby('month').pct.median().reindex(range(1, 13))
        ax2 = axes[r][1]
        ax2.axvspan(5.5, 9.5, color='#FEF3C7', lw=0, zorder=0)
        ax2.bar(m.index, m.values, color=col, width=0.72, zorder=2)
        ax2.set_xticks(range(1, 13)); ax2.set_xticklabels(list('JFMAMJJASOND'))
        ax2.grid(axis='y', color=GRID, lw=0.8)
        if r < 4:
            ax2.tick_params(labelbottom=False)
        t = 2 * np.pi * g.date.dt.day_of_year.to_numpy() / 365.25
        X = np.c_[np.ones(len(g)), np.cos(t), np.sin(t)]; yv = g.pct.to_numpy()
        b, *_ = np.linalg.lstsq(X, yv, rcond=None)
        r2 = 1 - ((yv - X @ b) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        stats[lake] = dict(median=g.pct.median(), peak=int(m.idxmax()), r2=r2, n=len(g),
                           water=int(g.usable.median()))
    axes[0][0].set_title('Candidate-bloom share of water (%), every scene 2021–2025', fontsize=15, loc='left',
                         fontweight='bold')
    axes[0][1].set_title('Median by month (%)', fontsize=15, loc='left', fontweight='bold')
    fig.text(0.99, 0.005, 'shaded: June–September', ha='right', fontsize=12, color=MUTED)
    return save(fig, 'seasonal_cycle'), stats


# ------------------------------------------------------------------ H1: real label map vs the same labels shuffled
def fig_h1_shuffle():
    folder = RESULTS / 'errormap_preds' / 'dense' / 'per_lake' / 'clear_lake'
    a = np.load(folder / 'case_assets.npz')

    def balance(n):
        u = a[f'{n}__usable'].astype(bool); rr = a[f'{n}__ref'].astype(bool) & u
        return min(int(rr.sum()), int(u.sum() - rr.sum()))
    scene = max({x.split('__')[0] for x in a.files}, key=balance)
    usable = a[f'{scene}__usable'].astype(bool); ref = a[f'{scene}__ref'].astype(bool) & usable
    rng = np.random.default_rng(0)
    shuf = np.zeros_like(ref); vals = ref[usable].copy(); rng.shuffle(vals); shuf[usable] = vals

    def D(lab):
        pairs = diff = 0
        for x, y, ux, uy in ((lab[:, :-1], lab[:, 1:], usable[:, :-1], usable[:, 1:]),
                             (lab[:-1], lab[1:], usable[:-1], usable[1:])):
            both = ux & uy; pairs += both.sum(); diff += (both & (x != y)).sum()
        return 100 * diff / pairs
    rr_, cc_ = np.where(usable)
    box = (slice(rr_.min() - 3, rr_.max() + 4), slice(cc_.min() - 3, cc_.max() + 4))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), gridspec_kw={'wspace': 0.05})
    for ax, lab, name in zip(axes, (ref, shuf), ('Real labels', 'Same labels, shuffled')):
        img = np.empty((*lab.shape, 3), np.uint8); img[:] = COLORS['ignored']
        img[usable & ~lab] = COLORS['tn']; img[usable & lab] = COLORS['tp']
        ax.imshow(img[box], interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(f'{name}\nneighbours disagree: {D(lab):.0f}%', fontsize=15, fontweight='bold')
    date = pd.to_datetime(scene.split('_')[-2]).strftime('%d %b %Y')
    fig.text(0.5, 0.01, f'Clear Lake, {date} · green = bloom label, white = water', ha='center', fontsize=12,
             color=MUTED)
    return save(fig, 'h1_shuffle'), (D(ref), D(shuf), scene)


# ------------------------------------------------------------------ summary forest plot: every H2/H3 change, 95% CI
def fig_forest():
    """Paired change vs Baseline (five-lake average per seed-run), mean and 95% Student-t CI over seed-runs, for
    macro-F1 and bloom IoU. Filled marker = CI excludes 0. Same numbers as the per-lake table's average row."""
    from matplotlib.lines import Line2D
    rows = []
    for c in COND:
        for s in P.SPLITS:
            for m in ('H2', 'H3'):
                rows.append((c, s, m))
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 8.4), sharey=True, gridspec_kw={'wspace': 0.08})
    ys = []
    y = 0
    for k, (c, s, m) in enumerate(rows):
        if k and rows[k - 1][1] != s:
            y += 0.6
        if k and rows[k - 1][0] != c:
            y += 0.9
        ys.append(y); y += 1
    for ax, key, name in zip(axes, ('f1', 'iou'), ('macro-F1', 'bloom IoU')):
        ax.axvline(0, color='#475569', lw=1.3, zorder=1)
        for yv, (c, s, m) in zip(ys, rows):
            ci = CI[(c, s)][m][key]
            mean, lo, hi = 100 * ci['mean'], 100 * ci['lo'], 100 * ci['hi']
            sig = lo > 0 or hi < 0
            col = ARM[m]
            ax.plot([lo, hi], [yv, yv], color=col, lw=3, solid_capstyle='round', zorder=2)
            ax.plot(mean, yv, 'o', ms=12, mfc=col if sig else 'white', mec=col, mew=2.5, zorder=3)
            ax.text(hi + 0.25, yv, f'{mean:+.1f}' if abs(mean) >= 0.05 else '0.0', va='center', fontsize=12.5, color=INK,
                    fontweight='bold' if sig else 'normal')
        ax.set_title(f'Change in {name} vs Baseline (pp)', fontsize=16, fontweight='bold')
        ax.grid(axis='x', color=GRID, lw=0.8); ax.tick_params(axis='x', labelsize=13)
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
        xl = ax.get_xlim(); ax.set_xlim(xl[0], xl[1] + 1.2)
    labels = []
    for c, s, m in rows:
        n = CI[(c, s)][m]['f1']['n']
        labels.append(f"{SPL[s]} · {m}  (λ {SUM[(c, s)]['lam'][m][0]:g}, n = {n})")
    axes[0].set_yticks(ys); axes[0].set_yticklabels(labels, fontsize=13.5)
    axes[0].invert_yaxis()
    for c in COND:
        yy = [yv for yv, r in zip(ys, rows) if r[0] == c]
        axes[0].text(-0.47, (min(yy) + max(yy)) / 2, f'{COND[c]}', transform=axes[0].get_yaxis_transform(),
                     rotation=90, ha='center', va='center', fontsize=16, fontweight='bold', color=INK)
    split_y = (max(yv for yv, r in zip(ys, rows) if r[0] == 'dense') +
               min(yv for yv, r in zip(ys, rows) if r[0] != 'dense')) / 2
    for ax in axes:
        ax.axhline(split_y, color='#94A3B8', lw=1.2)
    handles = [Line2D([], [], color=ARM['H2'], lw=3, marker='o', ms=10, mfc=ARM['H2'], label='H2 (plain)'),
               Line2D([], [], color=ARM['H3'], lw=3, marker='o', ms=10, mfc=ARM['H3'], label='H3 (edge-aware)'),
               Line2D([], [], color='#475569', lw=0, marker='o', ms=10, mfc='#475569', label='filled: 95% CI excludes 0'),
               Line2D([], [], color='#475569', lw=0, marker='o', ms=10, mfc='white', mew=2,
                      label='open: within noise')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=14, bbox_to_anchor=(0.55, -0.04))
    return save(fig, 'summary_forest')


# ------------------------------------------------------------------ H1 per lake: real vs shuffled disagreement (bars)
def fig_h1_bars():
    """Median share of neighbouring water-pixel pairs with different labels, real labels vs the same labels shuffled,
    per lake (scenes with both classes). Returns the figure and per-lake numbers."""
    d = pd.read_csv(ANALYSIS / 'h1_scenes.csv')
    e = d.loc[(d.bloom > 0) & (d.bloom < d.usable) & d.pairs.gt(0)]
    med = e.groupby('lake')[['d_obs', 'd_shuffled']].median().mul(100).reindex(LAKES)
    wins = e.assign(w=e.d_obs < e.d_shuffled).groupby('lake').w.agg(['sum', 'size']).reindex(LAKES)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    y = np.arange(len(LAKES))[::-1]
    h = 0.36
    ax.barh(y + h / 2, med.d_shuffled, h, color='#CBD5E1', label='Same labels, shuffled')
    ax.barh(y - h / 2, med.d_obs, h, color='#12876F', label='Real labels')
    for yy, (_, r) in zip(y, med.iterrows()):
        ax.text(r.d_shuffled + 0.3, yy + h / 2, f'{r.d_shuffled:.1f}%', va='center', fontsize=13, color=MUTED)
        ax.text(r.d_obs + 0.3, yy - h / 2, f'{r.d_obs:.1f}%', va='center', fontsize=13, color=INK, fontweight='bold')
    xmax = med.d_shuffled.max() * 1.42
    for yy, (_, r) in zip(y, med.iterrows()):
        ax.text(xmax * 0.995, yy, f'{r.d_shuffled / r.d_obs:.0f}× fewer', ha='right', va='center', fontsize=14,
                fontweight='bold', color='#12876F')
    ax.set_yticks(y, [LAKE[l] for l in LAKES], fontsize=14)
    ax.set_xlabel('Neighbouring pixel pairs that disagree (median over scenes, %)', fontsize=13)
    ax.set_xlim(0, xmax)
    ax.grid(axis='x', color=GRID); ax.tick_params(axis='y', length=0)
    ax.legend(frameon=False, fontsize=13, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2)
    return save(fig, 'h1_bars'), med, wins


# ------------------------------------------------------------------ the five lakes in true colour
def fig_lakes_rgb():
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    for ax, lake in zip(axes, LAKES):
        a = np.load(RESULTS / 'errormap_preds' / 'sparse0.001' / 'yearwise' / lake / 'case_assets.npz')
        n = max({k.split('__')[0] for k in a.files}, key=lambda k: int(a[f'{k}__usable'].sum()))
        rgb = a[f'{n}__rgb'].astype(float); ok = (rgb > 0) & (rgb < 65535)
        lo, hi = np.percentile(rgb[ok], [2, 98])
        ax.imshow(np.clip((rgb - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)); ax.axis('off')
        ax.set_title(LAKE[lake], fontsize=15, fontweight='bold')
    fig.tight_layout()
    return save(fig, 'lakes_rgb')


# ------------------------------------------------------------------ H1 with 1,000 real shuffles per scene
def h1_shuffle_table():
    """Median neighbour disagreement (%) over scenes with both classes: real labels vs the median of 1,000 random
    shuffles of the same labels over the same water pixels (analysis/h1_shuffles1000.py)."""
    d = pd.read_csv(ANALYSIS / 'h1_scenes_shuffles1000.csv')
    e = d.loc[(d.bloom > 0) & (d.bloom < d.usable) & d.pairs.gt(0)]
    t = e.groupby('lake')[['d_obs', 'sh1000_median']].median().mul(100).reindex(LAKES)
    t.loc['all five lakes'] = e[['d_obs', 'sh1000_median']].median().mul(100)
    t['ratio'] = t.sh1000_median / t.d_obs
    t.index = [LAKE.get(i, i) for i in t.index]
    t.columns = ['real labels (%)', 'shuffled, 1,000x (%)', 'ratio']
    stats = dict(scenes=len(e), all_scenes=len(d), real_lower=int((e.d_obs < e.sh1000_median).sum()),
                 below_every_shuffle=int((e.d_obs < e.sh1000_min).sum()))
    return t.round(2), stats


# ------------------------------------------------------------------ label-leak check
def fig_leak():
    """R² of NDCI rebuilt on held-out (2025) pixels from our six inputs vs from the label bands B4 + B5."""
    r = pd.read_csv(ANALYSIS / 'leak_reference_ordered.csv').set_index(['lake', 'inputs'])
    arms = (('six', 'Our six inputs (B2 B3 B6 B7 B8 B11)', '#009E73'), ('B4+B5', 'Label bands B4 + B5 (a real leak)', '#8A94A6'))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(LAKES))
    for i, (arm, lab, col) in enumerate(arms):
        v = np.array([r.loc[(l, arm), 'r2'] for l in LAKES])
        lo = np.array([r.loc[(l, arm), 'r2_lo'] for l in LAKES]); hi = np.array([r.loc[(l, arm), 'r2_hi'] for l in LAKES])
        pos = x - 0.2 + 0.4 * i
        ax.bar(pos, v, 0.38, color=col, label=lab, zorder=3)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt='none', ecolor=INK, capsize=3, lw=1, zorder=4)
        for p_, vv, h in zip(pos, v, hi):
            ax.annotate(f'{vv:.2f}', (p_, h), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=11)
    ax.axhline(0.95, color='#B91C1C', ls='--', lw=1.2); ax.text(4.45, 0.96, 'leak line 0.95', ha='right', color='#B91C1C')
    ax.set_xticks(x, [LAKE[l] for l in LAKES]); ax.set_ylim(0, 1.12); ax.set_ylabel('R² of NDCI, held-out pixels')
    ax.grid(axis='y', color=GRID, zorder=0); ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.13))
    return save(fig, 'leak_check')


# ------------------------------------------------------------------ crop size
def fig_crop():
    """Baseline test macro-F1 with 32x32 crops (8 per scene, batch 32) vs pixel-matched 64x64 crops (2 per scene,
    batch 8); mean ± SD over seeds 1-3."""
    d = pd.read_csv(ANALYSIS / 'crop_arm_means.csv').query("method == 'Baseline'")
    cases = [(c, s) for c in ('dense', 'sparse0.001') for s in ('per_lake', 'yearwise')]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(cases))
    for i, (g, lab, col) in enumerate((('p32c8b32', '32×32 crops', '#009E73'), ('p64c2b8', '64×64 crops', '#8A94A6'))):
        rows = [d.loc[d.condition.eq(c) & d.split.eq(s) & d.geometry.eq(g)].iloc[0] for c, s in cases]
        v = [r_.macro_f1_mean for r_ in rows]; sd = [r_.macro_f1_std for r_ in rows]
        pos = x - 0.2 + 0.4 * i
        ax.bar(pos, v, 0.38, yerr=sd, color=col, label=lab, capsize=3, zorder=3)
        for p_, vv in zip(pos, v):
            ax.text(p_, vv + 0.03, f'{vv:.2f}', ha='center', fontsize=11)
    ax.set_xticks(x, [f'{SPL[s]}\n{COND[c].lower()}' for c, s in cases]); ax.set_ylim(0.5, 0.9)
    ax.set_ylabel('Test macro-F1 (Baseline)'); ax.grid(axis='y', color=GRID, zorder=0); ax.legend(frameon=False)
    return save(fig, 'crop_size')


# ------------------------------------------------------------------ why H3 is not better than H2
def h3_edge_table():
    """Mean H3 weight on neighbour pairs that cross a real label edge vs pairs inside a patch (h3_edge_weights.py)."""
    t = pd.read_csv(ANALYSIS / 'h3_edges.csv').set_index('lake').reindex(LAKES)
    t.index = [LAKE[l] for l in t.index]
    return t[['mean_w_edge', 'mean_w_inside', 'pct_edge_w_below_half', 'pct_inside_w_below_half']].round(3)


def make_all():
    """Write every figure of the final deck to full_progress/figures/ and return their paths."""
    out = [fig_lakes_rgb(), fig_seasonal()[0], fig_h1_shuffle()[0], fig_h1()[0], fig_h1_bars()[0], fig_preproc()[0],
           fig_leak(), fig_learning()[0], fig_crop(), fig_coreset()[0], fig_dots(), fig_forest(),
           fig_errormaps('dense')[0], fig_errormaps('sparse0.001')[0]]
    return out


if __name__ == '__main__':
    for p in make_all():
        print(p)
