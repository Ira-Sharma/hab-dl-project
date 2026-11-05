#!/usr/bin/env python3
"""Experiment 12: residual modelling, information-preserving latent augmentation,
conditional GAN, and curriculum.  Six training-lake LOLO folds. No validation/test.

Run from D:\\Algal Bloom:
  python .\\d3motr1x\\scripts\\12_latent_augmentation_curriculum.py --encoder resnet18

This is an ablation benchmark for monthly mean temperature, NOT bloom prediction.
The 'Z' is a fold-trained PCA image latent, not a pretrained causal/shared latent.
GAN-generated samples are labelled by their conditioning TRAIN temperature; this
is an augmentation hypothesis, never evidence that synthetic labels are valid.
"""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm.auto import tqdm

COLORS={'mean':'#8C8C8C','ridge':'#4C72B0','residual':'#55A868',
        'gaussian':'#DD8452','gan':'#C44E52','gan_curriculum':'#8172B2'}
MODELS=list(COLORS)

class Regressor(nn.Module):
    def __init__(self,d):
        super().__init__();self.f=nn.Sequential(nn.Linear(d,24),nn.GELU(),nn.Linear(24,1))
    def forward(self,x):return self.f(x).squeeze(-1)
class Generator(nn.Module):
    def __init__(self,d,k=8):
        super().__init__();self.f=nn.Sequential(nn.Linear(k+1,32),nn.LeakyReLU(.2),nn.Linear(32,32),nn.LeakyReLU(.2),nn.Linear(32,d))
    def forward(self,noise,y):return self.f(torch.cat([noise,y[:,None]],1))
class Discriminator(nn.Module):
    def __init__(self,d):
        super().__init__();self.f=nn.Sequential(nn.Linear(d+1,32),nn.LeakyReLU(.2),nn.Linear(32,16),nn.LeakyReLU(.2),nn.Linear(16,1))
    def forward(self,z,y):return self.f(torch.cat([z,y[:,None]],1)).squeeze(-1)

def fit_gan(z,y,steps,seed):
    torch.manual_seed(seed)
    d=z.shape[1];G=Generator(d);D=Discriminator(d)
    go=torch.optim.Adam(G.parameters(),lr=.0005,betas=(.5,.9))
    do=torch.optim.Adam(D.parameters(),lr=.0005,betas=(.5,.9))
    z=torch.as_tensor(z,dtype=torch.float32);y=torch.as_tensor(y,dtype=torch.float32)
    n=len(y);b=min(24,n)
    loop=tqdm(range(steps),desc='GAN latent fit',leave=False,unit='step',mininterval=.5)
    for step in loop:
        ix=torch.randint(n,(b,));yr=y[ix];zr=z[ix]
        fake=G(torch.randn(b,8),yr).detach()
        ld=nn.functional.softplus(-D(zr,yr)).mean()+nn.functional.softplus(D(fake,yr)).mean()
        do.zero_grad();ld.backward();do.step()
        fake=G(torch.randn(b,8),yr)
        lg=nn.functional.softplus(-D(fake,yr)).mean()+.2*(fake-zr).square().mean()
        go.zero_grad();lg.backward();go.step()
        if step%50==0:loop.set_postfix(D=f'{ld.item():.2f}',G=f'{lg.item():.2f}')
    G.eval()
    with torch.no_grad():
        yy=y.repeat(2);noise=torch.randn(len(yy),8)
        synthetic=G(noise,yy).numpy()
    return synthetic,yy.numpy()

def train(z,y,kind,seed,epochs,aug=None,scale=.12):
    torch.manual_seed(seed);model=Regressor(z.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.08)
    x=torch.as_tensor(z,dtype=torch.float32);t=torch.as_tensor(y,dtype=torch.float32)
    if aug is not None:
        agx=torch.as_tensor(aug[0],dtype=torch.float32);agy=torch.as_tensor(aug[1],dtype=torch.float32)
    # proxy difficulty from residual relative to a simple training-only ridge fit;
    # this is only used for ordering, not selecting validation targets.
    ridge=Ridge(alpha=50).fit(z,y)
    difficulty=np.abs(ridge.predict(z)-y)
    order=np.argsort(difficulty)
    for epoch in range(epochs):
        if kind=='gan_curriculum':
            frac=.4+.6*(epoch/max(epochs-1,1))
            subset=order[:max(8,int(round(frac*len(order))))]
            xx,yy=x[subset],t[subset]
        else:xx,yy=x,t
        if kind=='gaussian':
            # Fold-trained latent variability; same target for mild perturbation.
            std=x.std(dim=0,unbiased=False).clamp_min(.01)
            xx=torch.cat([xx,xx+scale*std*torch.randn_like(xx)],0)
            yy=torch.cat([yy,yy],0)
        if kind in ('gan','gan_curriculum') and aug is not None:
            xx=torch.cat([xx,agx],0);yy=torch.cat([yy,agy],0)
        p=model(xx)
        loss=nn.functional.huber_loss(p,yy,delta=.75)
        opt.zero_grad();loss.backward();opt.step()
    model.eval();return model

def figure_settings():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
      'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
      'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,
      'savefig.dpi':250,'axes.titleweight':'bold'})

def savefig(fig,root,name):
    fig.savefig(root/f'{name}.png',dpi=250,bbox_inches='tight')
    fig.savefig(root/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

def draw(df,out,tag):
    figure_settings();root=out/'plots';root.mkdir(parents=True,exist_ok=True)
    lake=df.groupby('lake').agg({f'se_{m}':'mean' for m in MODELS})
    # Fig 1: paired comparisons per lake, each line is a held-out domain.
    models=['ridge','residual','gaussian','gan','gan_curriculum']
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.6),gridspec_kw={'width_ratios':[1.2,1]})
    ax=axes[0];xs=np.arange(len(models))
    for lake_name,row in lake.iterrows():
        vv=[np.sqrt(row[f'se_{m}']) for m in models]
        ax.plot(xs,vv,marker='o',lw=1.4,alpha=.7,label=lake_name.title())
    ax.set_xticks(xs,['Ridge','Residual','Gaussian Z','GAN Z','GAN +\ncurriculum']);ax.set_ylabel('Held-out-lake RMSE (°C)')
    ax.set_title('A | Consistency across unseen lakes',loc='left');ax.grid(axis='y',alpha=.15)
    ax.legend(title='Held-out lake',frameon=False,fontsize=8,ncol=2)
    ax=axes[1]
    for j,m in enumerate(models):
        delta=(lake[f'se_{m}']-lake['se_ridge']).to_numpy()
        ax.scatter(np.full(len(delta),j)+np.linspace(-.14,.14,len(delta)),delta,s=30,color=COLORS[m],alpha=.85)
        ax.plot([j-.22,j+.22],[np.median(delta)]*2,lw=2,color='#222222')
    ax.axhline(0,color='black',lw=1,ls='--');ax.set_xticks(xs,['Ridge','Residual','Gaussian Z','GAN Z','GAN +\ncurriculum'])
    ax.set_ylabel('Δ MSE versus ridge (°C²); lower is better');ax.set_title('B | Per-lake improvement or regression',loc='left');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Experiment 12 | Does synthetic latent variation help geographic transfer?',y=1.03,fontweight='bold')
    fig.tight_layout();savefig(fig,root,f'12_01_cross_lake_effects_{tag}')
    # Fig 2: measured vs predicted, ridge and candidate GAN method.
    fig,ax=plt.subplots(figsize=(7.8,6.1))
    xx=df['y_true'].to_numpy();lo=min(xx.min(),df['pred_gan_curriculum'].min(),df['pred_ridge'].min())-2
    hi=max(xx.max(),df['pred_gan_curriculum'].max(),df['pred_ridge'].max())+2
    ax.plot([lo,hi],[lo,hi],color='#555555',ls='--',label='Perfect prediction',lw=1)
    ax.scatter(xx,df['pred_ridge'],s=33,color=COLORS['ridge'],alpha=.75,label='Ridge reference')
    ax.scatter(xx,df['pred_gan_curriculum'],s=33,color=COLORS['gan_curriculum'],alpha=.65,label='GAN + curriculum')
    ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Measured air temperature (°C)',ylabel='Predicted air temperature (°C)')
    ax.set_title('Held-out predictions | real lake-months only',loc='left');ax.legend(frameon=False);ax.grid(alpha=.12)
    fig.tight_layout();savefig(fig,root,f'12_02_prediction_calibration_{tag}')
    # Fig 3: weighted and unweighted league table, to avoid one site dominating.
    fig,ax=plt.subplots(figsize=(9,4.8))
    weighted=[df[f'se_{m}'].mean() for m in MODELS]
    equal=[lake[f'se_{m}'].mean() for m in MODELS]
    xs=np.arange(len(MODELS));w=.33
    ax.bar(xs-w/2,weighted,width=w,color='#4C72B0',label='Pooled across lake-months')
    ax.bar(xs+w/2,equal,width=w,color='#DD8452',label='Equal-weighted across lakes')
    ax.set_xticks(xs,['Mean','Ridge','Residual','Gaussian Z','GAN Z','GAN +\ncurriculum'])
    ax.set(ylabel='LOLO MSE (°C²)',title='Evaluation weighting changes the conclusion')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False)
    fig.tight_layout();savefig(fig,root,f'12_03_aggregation_sensitivity_{tag}')
    return root

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder',choices=['resnet18','rgb-stats'],default='resnet18')
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--epochs',type=int,default=160)
    p.add_argument('--gan-steps',type=int,default=180)
    p.add_argument('--seed',type=int,default=261105)
    p.add_argument('--pca',type=int,default=8)
    a=p.parse_args();torch.set_num_threads(2);np.random.seed(a.seed)
    scripts=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('exp10',scripts/'10_cross_lake_recoverability.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    groups,X,Y,cols,out=mod.load_groups(a.repo,a.encoder)
    label='climate_air_temp_mean';idx=cols.index(label);y=Y[:,idx]
    lakes=groups['lake'].to_numpy();pred=[];diag=[]
    print(f'Experiment 12: {len(y)} unique train lake-months / {len(np.unique(lakes))} training lakes; no validation or test access')
    print('Monthly temperature proxy only. PCA Z; GAN fit from training groups only.')
    for fold,lake in enumerate(tqdm(sorted(set(lakes)),desc='Held-out lakes',unit='lake')):
        tr=lakes!=lake;te=~tr
        sx=StandardScaler().fit(X[tr]);xt=sx.transform(X[tr]);xv=sx.transform(X[te])
        k=min(a.pca,len(xt)-1,xt.shape[1]);pc=PCA(n_components=k,svd_solver='full').fit(xt)
        zt=pc.transform(xt);zv=pc.transform(xv)
        zs=StandardScaler().fit(zt);zt=zs.transform(zt);zv=zs.transform(zv)
        ym=float(y[tr].mean());ys=max(float(y[tr].std()),1.e-3)
        yt=(y[tr]-ym)/ys
        # Ridge reference directly predicts residual to train mean.
        reg=Ridge(alpha=100).fit(zt,yt)
        pp={'mean':np.full(te.sum(),ym),'ridge':ym+ys*reg.predict(zv)}
        synth=fit_gan(zt,yt,a.gan_steps,a.seed+fold)
        diag.append({'outer_lake':lake,'gan_synthetic_size':len(synth[1]),'train_groups':int(tr.sum()),
                     'z_pca_variance_ratio':float(pc.explained_variance_ratio_.sum())})
        for name in ['residual','gaussian','gan','gan_curriculum']:
            mdl=train(zt,yt,name,a.seed+fold,a.epochs,aug=synth if name.startswith('gan') else None)
            with torch.no_grad():pv=mdl(torch.tensor(zv,dtype=torch.float32)).numpy()
            pp[name]=ym+ys*pv
        g=groups.loc[te].reset_index(drop=True)
        for j,actual in enumerate(y[te]):
            row={'group_id':g.group_id.iloc[j],'lake':lake,'y_true':float(actual)}
            for name in MODELS:
                row[f'pred_{name}']=float(pp[name][j]);row[f'se_{name}']=float((pp[name][j]-actual)**2)
            pred.append(row)
        print(f'  {lake:<10} '+' '.join(f'{n}:{np.mean((pp[n]-y[te])**2):.1f}' for n in MODELS),flush=True)
    tag=a.encoder.replace('-','_');out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(pred);df.to_csv(out/f'12_lolo_predictions_{tag}.csv',index=False)
    pd.DataFrame(diag).to_csv(out/f'12_gan_diagnostics_{tag}.csv',index=False)
    folder=draw(df,out,tag)
    agg=df.groupby('lake').agg({f'se_{n}':'mean' for n in MODELS})
    tab=pd.DataFrame([{'method':m,'pooled_mse':round(df[f'se_{m}'].mean(),4),
        'equal_lake_mse':round(agg[f'se_{m}'].mean(),4),
        'lakes_better_than_ridge':int((agg[f'se_{m}']<agg['se_ridge']).sum())} for m in MODELS])
    tab.to_csv(out/f'12_summary_{tag}.csv',index=False)
    lines=['# Experiment 12 — Latent augmentation and curriculum', '',
        '- Task: air temperature, not HAB.',
        '- Six leave-one-training-lake-out folds; official validation/test untouched.',
        '- One sample per independent lake-month; fold-fitted image PCA latent Z.',
        '- Conditional GAN is trained only on outer-fold training groups; synthetic temperatures are conditioning values, not independently verified labels.',
        '- Model settings are fixed before scoring outer folds; no tuning using held-out predictions.',
        '- Curriculum ranks training groups by in-sample ridge residual; interpret this as a heuristic, not validated difficulty.',
        '- Very small N: GAN may memorize, collapse, or distort the latent-target relationship.',
        '- This benchmark does not implement the future image+climate teacher/student distillation model.', '',
        '| Model | Pooled MSE (°C²) | Equal-lake MSE (°C²) | Lakes improved vs ridge |',
        '|---|---:|---:|---:|']
    for _,r in tab.iterrows():lines.append(f"| {r['method']} | {r['pooled_mse']:.4f} | {r['equal_lake_mse']:.4f} | {int(r['lakes_better_than_ridge'])}/6 |")
    lines+=['','## Methodological references',
        '- Li et al., ICCV 2021: A Simple Feature Augmentation for Domain Generalization.',
        '- Zhou et al., ICLR 2021: Domain Generalization with MixStyle.',
        '- Bengio et al., ICML 2009: Curriculum Learning.',
        '- Lopez-Paz et al., ICLR 2016: Unifying Distillation and Privileged Information (future extension).']
    report=out/f'12_latent_augmentation_{tag}.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n' + tab.to_string(index=False));print('Report:',report);print('Figures:',folder)
if __name__=='__main__':main()
