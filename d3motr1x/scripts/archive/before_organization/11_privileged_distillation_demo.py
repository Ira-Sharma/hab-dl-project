#!/usr/bin/env python3
"""Experiment 11 — climate-privileged teacher → image-only student.

Run from D:\\Algal Bloom:
  python .\\d3motr1x\\scripts\\11_privileged_distillation_demo.py --encoder resnet18

Task: Predict monthly MEAN AIR TEMPERATURE. The teacher sees image embeddings +
wind/pressure/cloud descriptors only; all temperature-derived teacher predictors
are excluded. Student sees image embeddings only at train time and inference.

Six outer leave-one-TRAIN-lake-out folds; official validation and test excluded.
One averaged image per distinct lake-month: no image-level pseudoreplication.
In each outer fold, teacher pseudo-labels are produced through inner lake-held-out
folds (no in-sample teacher targets). Reliability weights use inner-fold absolute
teacher errors on training lake-months only. No GAN/curriculum claim is made.

This is a proof-of-concept of privileged information distillation on a climate
surrogate task, NOT a HAB predictor. Dataset has only 71 independent train groups.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import torch
    from torch import nn
except ImportError as e:
    raise SystemExit('Install PyTorch in physiodecomp: conda/pip install torch') from e
try:
    from tqdm.auto import tqdm
except ImportError as e:
    raise SystemExit('Install tqdm: pip install tqdm') from e

COLORS={'mean':'#8C8C8C','image_only':'#4C72B0','distilled':'#DD8452','gated':'#55A868'}
METHODS=['mean','image_only','distilled','gated']

def load_data(repo, encoder):
    # Reuse the strict manifest joins and group aggregation tested in Exp 10.
    scripts = Path(__file__).resolve().parent
    if str(scripts) not in sys.path: sys.path.insert(0, str(scripts))
    import importlib.util
    source = scripts / '10_cross_lake_recoverability.py'
    if not source.exists():
        raise FileNotFoundError('Requires d3motr1x/scripts/10_cross_lake_recoverability.py')
    spec=importlib.util.spec_from_file_location('exp10_loader', source)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    groups,X,Y,cols,out=mod.load_groups(repo,encoder)
    target='climate_air_temp_mean'
    if target not in cols: raise ValueError('Missing monthly air temperature mean')
    y=Y[:,cols.index(target)]
    privileged=[j for j,c in enumerate(cols) if not c.startswith('climate_air_temp_')]
    C=Y[:,privileged]
    if C.shape[1] != 21: raise ValueError(f'Expected 21 wind/pressure/cloud vars, got {C.shape[1]}')
    if len(groups)!=71 or groups.lake.nunique()!=6:
        print(f'NOTE: Found {len(groups)} train groups across {groups.lake.nunique()} lakes (expected 71/6).')
    return groups,X,y,C,out

class Student(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def fit_student(z, targets, teacher_oof, weights, mode, *, epochs, lr, kd, seed, desc):
    torch.manual_seed(seed)
    model=Student(z.shape[1])
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.02)
    x=torch.tensor(z,dtype=torch.float32)
    y=torch.tensor(targets,dtype=torch.float32)
    t=torch.tensor(teacher_oof,dtype=torch.float32)
    w=torch.tensor(weights,dtype=torch.float32)
    loop=tqdm(range(epochs),desc=desc,leave=False,unit='epoch',mininterval=.3)
    for ep in loop:
        model.train(); optim.zero_grad(set_to_none=True)
        p=model(x)
        supervised=(p-y).square().mean()
        if mode=='image_only': loss=supervised
        elif mode=='distilled': loss=supervised+kd*(p-t).square().mean()
        else: loss=supervised+kd*(w*(p-t).square()).mean()
        loss.backward();optim.step()
        if ep%25==0 or ep==epochs-1:
            loop.set_postfix(loss=f'{float(loss.detach()):.3f}',supervised=f'{float(supervised.detach()):.3f}')
    model.eval()
    return model

def teacher_predict(train_X, train_C, train_y, target_X, target_C, alpha):
    sc=StandardScaler().fit(train_C)
    tc=sc.transform(train_C); vc=sc.transform(target_C)
    feats=np.column_stack((train_X,tc))
    pred=np.column_stack((target_X,vc))
    return Ridge(alpha=alpha).fit(feats,train_y).predict(pred)

def inner_oof(Z,C,y,lakes,alpha):
    pseudo=np.full(len(y),np.nan)
    for lake in sorted(set(lakes)):
        a=lakes!=lake;b=~a
        if a.sum()<4: raise ValueError('Too few inner training groups')
        pseudo[b]=teacher_predict(Z[a],C[a],y[a],Z[b],C[b],alpha)
    if not np.isfinite(pseudo).all():raise ValueError('Missing OOF teacher predictions')
    return pseudo

def draw(df,report,out,tag):
    folder=out/'plots';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':220,'figure.facecolor':'white'})
    labels=['Climate mean','Image only','Distilled','Reliability gated']
    means=np.array([df[f'se_{m}'].mean() for m in METHODS]); cols=[COLORS[m] for m in METHODS]
    fig,ax=plt.subplots(figsize=(9,5.3))
    bars=ax.bar(labels,means,color=cols,width=.66)
    for b,v in zip(bars,means):ax.text(b.get_x()+b.get_width()/2,v+max(means)*.012,f'{v:.2f}',ha='center',fontsize=11)
    ax.set(ylabel='LOLO MSE (°C²)',title='Can privileged climate data improve an image-only student?')
    ax.set_ylim(0,max(means)*1.18);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(folder/f'11_01_student_comparison_{tag}.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.4))
    for method in ['image_only','distilled','gated']:
        ax.scatter(df.y_true,df[f'pred_{method}'],s=28,alpha=.7,label=method.replace('_',' ').title(),c=COLORS[method])
    bounds=[min(df.y_true.min(),*[df[f'pred_{m}'].min() for m in METHODS])-1,max(df.y_true.max(),*[df[f'pred_{m}'].max() for m in METHODS])+1]
    ax.plot(bounds,bounds,'--',color='#555555',lw=1.3,label='Perfect prediction')
    ax.set(xlabel='Measured monthly mean air temperature (°C)',ylabel='Predicted (°C)',
           title='Held-out training lakes: temperature predictions',xlim=bounds,ylim=bounds)
    ax.legend(frameon=False,ncol=2);ax.grid(alpha=.13)
    fig.tight_layout();fig.savefig(folder/f'11_02_predictions_{tag}.png');plt.close(fig)
    lake_err=df.groupby('lake').agg(**{m:(f'se_{m}','mean') for m in METHODS})
    fig,ax=plt.subplots(figsize=(10,5.2))
    x=np.arange(len(lake_err));w=.2
    for i,m in enumerate(METHODS):
        ax.bar(x+(i-1.5)*w,lake_err[m],width=w,color=COLORS[m],label=labels[i])
    ax.set_xticks(x,[s.title() for s in lake_err.index]);ax.set(ylabel='MSE (°C²)',title='Performance by held-out lake')
    ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.02))
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(folder/f'11_03_by_lake_{tag}.png');plt.close(fig)
    return folder

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--encoder',choices=['rgb-stats','resnet18'],default='resnet18')
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--epochs',type=int,default=140)
    ap.add_argument('--pca-dim',type=int,default=8)
    ap.add_argument('--teacher-alpha',type=float,default=12.)
    ap.add_argument('--kd-weight',type=float,default=.35)
    ap.add_argument('--lr',type=float,default=.008)
    ap.add_argument('--seed',type=int,default=261105)
    args=ap.parse_args();np.random.seed(args.seed);torch.set_num_threads(2)
    groups,X,y,C,out=load_data(args.repo,args.encoder)
    lakes=groups.lake.to_numpy(); pred_rows=[];gate_rows=[]
    print(f'Task: predict monthly air temperature; teacher privileges: wind/pressure/cloud only')
    print(f'{len(y)} unique lake-months, {len(set(lakes))} training lakes. Official validation/test excluded.')
    for fold,lake in enumerate(tqdm(sorted(set(lakes)),desc='Outer lake-held-out CV',unit='lake')):
        tr=lakes!=lake;va=~tr
        sx=StandardScaler().fit(X[tr]);Xtr=sx.transform(X[tr]);Xva=sx.transform(X[va])
        k=min(args.pca_dim,len(Xtr)-1,Xtr.shape[1]);pca=PCA(n_components=k,svd_solver='full').fit(Xtr)
        Xtr=pca.transform(Xtr);Xva=pca.transform(Xva)
        zs=StandardScaler().fit(Xtr);Xtr=zs.transform(Xtr);Xva=zs.transform(Xva)
        sy=StandardScaler().fit(y[tr].reshape(-1,1));Ytr=sy.transform(y[tr,None]).ravel()
        Ctr=C[tr];Vtr=lakes[tr]
        # Teacher's privileged descriptors scaled independently within each inner/outer training split.
        pseudo=inner_oof(Xtr,Ctr,Ytr,Vtr,args.teacher_alpha)
        oof_err=np.abs(pseudo-Ytr)
        # Training-only sample reliability: low OOF error = more trusted teacher signal.
        # No validation targets are ever used for weights or hyperparameter tuning.
        scale=max(float(np.median(oof_err)),.1)
        gate=np.clip(np.exp(-oof_err/scale),.05,1.)
        gate=gate/max(float(gate.mean()),.1) # keep KD strength comparable
        # One common initialization for student arms, but separate gradient trajectories.
        models={}
        for ix,mode in enumerate(['image_only','distilled','gated']):
            models[mode]=fit_student(Xtr,Ytr,pseudo,gate,mode,epochs=args.epochs,
                            lr=args.lr,kd=args.kd_weight,seed=args.seed+fold,
                            desc=f'{lake:<9} {mode:<10}')
        with torch.no_grad():
            x=torch.tensor(Xva,dtype=torch.float32)
            preds={m:sy.inverse_transform(models[m](x).numpy().reshape(-1,1)).ravel() for m in models}
        preds['mean']=np.repeat(y[tr].mean(),va.sum())
        gt=y[va];g=groups.loc[va].reset_index(drop=True)
        for j in range(len(gt)):
            r={'group_id':g.group_id.iloc[j],'lake':lake,'month':int(g.month.iloc[j]),
               'y_true':float(gt[j]),'n_images':int(g.n_images.iloc[j])}
            for m in METHODS:
                r[f'pred_{m}']=float(preds[m][j]);r[f'se_{m}']=float((preds[m][j]-gt[j])**2)
            pred_rows.append(r)
        gate_rows.extend([{'outer_lake':lake,'train_lake':la,'oof_teacher_abs_error_scaled':float(err),
                           'gate_weight':float(w)} for la,err,w in zip(Vtr,oof_err,gate)])
        print(f'  {lake:10s} n={va.sum():2d} | '+ ' '.join(f'{m}={np.mean((preds[m]-gt)**2):.2f}' for m in METHODS),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    tag=args.encoder.replace('-','_')
    df=pd.DataFrame(pred_rows);df.to_csv(out/f'11_privileged_student_predictions_{tag}.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(out/f'11_training_gate_diagnostics_{tag}.csv',index=False)
    means={m:float(df[f'se_{m}'].mean()) for m in METHODS}
    path=draw(df,gate_rows,out,tag)
    s=['# Experiment 11 — Privileged climate teacher, image-only student',
       '',f'- Encoder: {args.encoder}',
       '- Task: monthly mean air temperature; NO HAB labels.',
       '- Teacher: image + wind/pressure/cloud descriptors (temperature-related predictors removed).',
       '- Student: image only; no climate inputs at inference.',
       '- Outer CV: held-out lake, training split only. 71 independent lake-months / six lakes.',
       '- Teacher pseudo-targets: inner held-out-lake predictions on the training fold.',
       '- Reliability gate: exponential weights from absolute inner-OOF teacher errors, learned using training targets only.',
       '- Each model optimized with identical student architecture, initialization, epochs, and supervised objective.',
       '- Scores are pooled across lake-months, not equal-weighted over lakes.',
       '', '|Model|MSE (°C²)|RMSE (°C)|','|---|---:|---:|']
    for m in METHODS:s.append(f'|{m}|{means[m]:.4f}|{np.sqrt(means[m]):.4f}|')
    gain=(means['image_only']-means['gated'])/means['image_only']*100
    s+=['',f'- Gated versus image-only change: {gain:+.2f}% (positive means lower MSE).',
        '- Distillation success is NOT assumed. All three students use the same image representation.',
        '- Teacher climate measurements may themselves be correlated; no causal claims follow.',
        '- This tests temperature prediction, not bloom prediction, and does not validate a GAN or curriculum.',
        '- Teacher only sees privileged climate at TRAINING; distillation on train samples uses inner out-of-lake teacher predictions.',
        '',f'- Figures: `{path}`']
    report=out/f'11_privileged_student_demo_{tag}.md';report.write_text('\n'.join(s)+'\n',encoding='utf-8')
    print('Overall LOLO MSE:',{k:round(v,4) for k,v in means.items()})
    print('Report:',report);print('Plots:',path)

if __name__=='__main__':main()
