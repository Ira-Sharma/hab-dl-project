"""Train-only lake CV: learned multimodal shared Z, image-only distillation.

No HAB labels; target is 28 monthly climate descriptors. Fixed exploratory
hyperparameters, no outer-fold selection. Run with the physiodecomp environment.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import platform
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


def preprocess(a, b, k=8):
    sx = StandardScaler().fit(a)
    pca = PCA(n_components=min(k, len(a)-1, a.shape[1]), svd_solver='full').fit(sx.transform(a))
    za, zb = pca.transform(sx.transform(a)), pca.transform(sx.transform(b))
    sz = StandardScaler().fit(za)
    return sz.transform(za), sz.transform(zb), (sx, pca, sz)


def reliability(X, Y, lakes):
    """Inner lake-OOF image->climate predictability; all transforms refit inside.

    This is sample reliability, NOT teacher accuracy or predictive uncertainty.
    OOF errors use outer-training targets only and never affect outer scoring.
    """
    errors = np.full(len(Y), np.nan)
    for lake in sorted(set(lakes)):
        tr = lakes != lake
        a, b, _ = preprocess(X[tr], X[~tr])
        sy = StandardScaler().fit(Y[tr])
        p = Ridge(alpha=100.).fit(a, sy.transform(Y[tr])).predict(b)
        errors[~tr] = np.mean((p-sy.transform(Y[~tr]))**2, axis=1)
    assert np.isfinite(errors).all()
    w = np.clip(np.exp(-errors/max(np.median(errors), .1)), .05, 1.)
    return w/w.mean(), errors


class ImageStudent(nn.Module):
    def __init__(self, d, targets):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 4))
        self.decoder = nn.Linear(4, targets)

    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z)


class SharedTeacher(nn.Module):
    def __init__(self, d, targets):
        super().__init__()
        self.image = ImageStudent(d, targets).encoder
        self.climate = nn.Sequential(nn.Linear(targets, 16), nn.Tanh(), nn.Linear(16, 4))
        self.decoder = nn.Linear(4, targets)

    def forward(self, x, c):
        zi, zc = self.image(x), self.climate(c)
        return zi, zc, self.decoder(zi), self.decoder(zc)


def fit_teacher(x, y, seed, epochs):
    torch.manual_seed(seed)
    model = SharedTeacher(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.05)
    for _ in range(epochs):
        opt.zero_grad()
        zi, zc, pi, pc = model(x, y)
        # Common decoder puts both modalities in the same learned coordinate system.
        # Climate autoencoding is training supervision, never a held-out predictor.
        loss = (pi-y).square().mean() + (pc-y).square().mean() + .1*(zi-zc).square().mean()
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        zi, zc, _, _ = model(x, y)
        z = ((zi+zc)/2).detach()
        center = z.mean(0)
        scale = z.std(0, unbiased=False).clamp_min(.1)
    return model, z, center, scale


def fit_student(x, y, z, center, scale, w, mode, seed, epochs):
    torch.manual_seed(seed)  # identical init for A/B/C/D within each fold/seed
    model = ImageStudent(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.05)
    order = torch.argsort(w, descending=True, stable=True)
    for ep in range(epochs):
        # D progressively admits 35% -> 100% by halfway; then all-data training.
        frac = min(1., .35+.65*ep/max(1, epochs//2)) if mode == 'D' else 1.
        idx = order[:max(2, int(np.ceil(len(x)*frac)))]
        opt.zero_grad()
        zs, p = model(x[idx])
        loss = (p-y[idx]).square().mean()
        if mode != 'A':
            err = ((zs-z[idx])/scale).square().mean(1)
            weight = w[idx] if mode in ('C', 'D') else torch.ones_like(err)
            loss = loss + .1*(weight*err).sum()/weight.sum()
        loss.backward(); opt.step()
    model.eval()
    return model


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    spec = importlib.util.spec_from_file_location('exp10', args.repo/'d3motr1x/scripts/10_cross_lake_recoverability.py')
    exp10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp10)
    g, X, Y, columns, _ = exp10.load_groups(args.repo, 'resnet18')
    assert g.group_id.is_unique and g.lake.nunique() == 6 and len(g) == 71
    args.output.mkdir(parents=True, exist_ok=True)
    rows, diagnostics, audit = [], [], []
    lakes = g.lake.to_numpy()
    for lake in sorted(set(lakes)):
        tr = lakes != lake; va = ~tr
        a, b, transforms = preprocess(X[tr], X[va])
        sy = StandardScaler().fit(Y[tr]); ya, yb = sy.transform(Y[tr]), sy.transform(Y[va])
        weights, err = reliability(X[tr], Y[tr], lakes[tr])
        x, y = torch.tensor(a, dtype=torch.float32), torch.tensor(ya, dtype=torch.float32)
        w = torch.tensor(weights, dtype=torch.float32)
        audit.append({'heldout_lake': lake, 'fit_groups':g.group_id[tr].tolist(), 'score_groups':g.group_id[va].tolist()})
        assert not set(g.group_id[tr]) & set(g.group_id[va])
        for gid, e, wi in zip(g.group_id[tr], err, weights):
            diagnostics.append(dict(heldout_lake=lake,group_id=gid,inner_oof_mse=e,reliability=wi))
        baseline = {'mean':np.zeros_like(yb), 'ridge':Ridge(alpha=100.).fit(a, ya).predict(b)}
        for seed in args.seeds:
            teacher, z, center, scale = fit_teacher(x,y,seed,args.epochs)
            predictions = dict(baseline)
            states = {}
            for mode in ['A','B','C','D']:
                student = fit_student(x,y,z,center,scale,w,mode,seed,args.epochs)
                with torch.no_grad():
                    predictions[mode] = student(torch.tensor(b,dtype=torch.float32))[1].numpy()
                states[mode] = student.state_dict()
            if args.checkpoints:
                import joblib
                folder=args.output/'checkpoints';folder.mkdir(exist_ok=True)
                torch.save({'teacher':teacher.state_dict(),'students':states,'columns':columns,
                            'latent_center':center,'latent_scale':scale},folder/f'{lake}_{seed}.pt')
                joblib.dump({'image_transforms':transforms,'target_scaler':sy},folder/f'{lake}_{seed}_scalers.joblib')
            for j, item in enumerate(g[va].itertuples(index=False)):
                r=dict(group_id=item.group_id,lake=lake,seed=seed,n_images=item.n_images)
                for mode, p in predictions.items():
                    r[f'err_{mode}']=float(np.mean((p[j]-yb[j])**2))
                    # Per-target, physical-unit predictions for reproducible scoring.
                    native=sy.inverse_transform(p)
                    for k,col in enumerate(columns):
                        r[f'pred_{mode}__{col}']=float(native[j,k])
                for k,col in enumerate(columns):r[f'true__{col}']=float(Y[va][j,k])
                rows.append(r)
        print('Held out',lake,'|',len(g[va]),'groups; completed',len(args.seeds),'seeds',flush=True)
    df=pd.DataFrame(rows);df.to_csv(args.output/'14_predictions.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(args.output/'14_reliability.csv',index=False)
    (args.output/'14_fold_audit.json').write_text(json.dumps(audit,indent=2))
    # Average errors over seeds; do not score an ensemble prediction as a single run.
    grouped=df.groupby(['lake','group_id'])[[f'err_{m}' for m in ['mean','ridge','A','B','C','D']]].mean()
    lake_errors=grouped.groupby('lake').mean()
    summary=pd.DataFrame({'pooled_month_MSE':grouped.mean(),'equal_lake_MSE':lake_errors.mean()})
    summary.to_csv(args.output/'14_summary.csv')
    seed_summary=df.groupby(['seed','lake'])[['err_A','err_B','err_C','err_D']].mean().groupby('seed').mean()
    seed_summary.to_csv(args.output/'14_seed_summary.csv')
    hashes={}
    for name in ['01_multimodal_manifest.csv','02_lake_split_manifest.csv','05_image_embeddings_resnet18.npz']:
        hashes[name]=hashlib.sha256((args.repo/'d3motr1x/results'/name).read_bytes()).hexdigest()
    config={'seeds':args.seeds,'epochs':args.epochs,'latent_dim':4,'pca_dim':8,'kd':.1,
            'lr':.003,'weight_decay':.05,'ridge_alpha':100.,'hashes':hashes,
            'python':platform.python_version(),'torch':torch.__version__,
            'train_groups':len(g),'train_lakes':sorted(set(lakes)),
            'policy':'fixed exploratory settings; no tuning or early stopping on outer lake; validation/test not evaluated'}
    (args.output/'14_run.json').write_text(json.dumps(config,indent=2))
    print(summary.to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--output',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[26010,26011,26012,26013,26014])
    p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--checkpoints',action='store_true')
    a=p.parse_args()
    if a.epochs<2 or not a.seeds:p.error('Need at least two epochs and one seed')
    if a.output is None:a.output=a.repo/'d3motr1x/results/checkin_shared_z'
    run(a)
