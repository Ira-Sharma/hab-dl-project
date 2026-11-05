"""Replay every saved held-out prediction and check the train-only fold audit.

Does not open any source image or evaluate official validation/test groups.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np
import pandas as pd
import torch
import joblib


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def verify(repo,out):
    scripts=repo/'d3motr1x/scripts'
    loader=load_module('exp10',scripts/'10_cross_lake_recoverability.py')
    pipeline=load_module('pipeline',Path(__file__).with_name('14_shared_z_pipeline.py'))
    groups,X,Y,columns,_=loader.load_groups(repo,'resnet18')
    pred=pd.read_csv(out/'14_predictions.csv')
    audit=json.loads((out/'14_fold_audit.json').read_text())
    cfg=json.loads((out/'14_run.json').read_text())
    assert len(pred)==len(groups)*len(cfg['seeds'])
    assert pred[['group_id','seed']].duplicated().sum()==0
    assert np.isfinite(pred.select_dtypes('number')).all().all()
    replay_error=0.
    for fold in audit:
        lake=fold['heldout_lake'];tr=groups.lake.ne(lake).to_numpy();va=~tr
        assert set(fold['fit_groups'])==set(groups.group_id[tr])
        assert set(fold['score_groups'])==set(groups.group_id[va])
        assert not set(fold['fit_groups']) & set(fold['score_groups'])
        for seed in cfg['seeds']:
            folder=out/'checkpoints'
            saved=torch.load(folder/f'{lake}_{seed}.pt',weights_only=True)
            transforms=joblib.load(folder/f'{lake}_{seed}_scalers.joblib')
            sx,pca,sz=transforms['image_transforms'];sy=transforms['target_scaler']
            z=sz.transform(pca.transform(sx.transform(X[va])))
            rows=pred.loc[(pred.lake==lake)&(pred.seed==seed)].set_index('group_id').loc[groups.group_id[va]]
            for mode in ['A','B','C','D']:
                student=pipeline.ImageStudent(z.shape[1],len(columns))
                student.load_state_dict(saved['students'][mode]);student.eval()
                with torch.no_grad():p=student(torch.tensor(z,dtype=torch.float32))[1].numpy()
                native=sy.inverse_transform(p)
                expected=rows[[f'pred_{mode}__{c}' for c in columns]].to_numpy()
                replay_error=max(replay_error,float(np.max(np.abs(native-expected))))
                np.testing.assert_allclose(native,expected,atol=1e-5,rtol=1e-6)
                mse=((p-sy.transform(Y[va]))**2).mean(1)
                np.testing.assert_allclose(mse,rows[f'err_{mode}'],rtol=1e-5)
        print('Verified checkpoints:',lake,flush=True)
    # Refit the original baseline without calling its plotting/permutation code.
    for encoder in ['rgb-stats','resnet18']:
        g,x,y,_,_=loader.load_groups(repo,encoder)
        original=pd.read_csv(repo/f'd3motr1x/results/10_lolo_group_errors_{encoder.replace("-","_")}.csv').set_index('group_id')
        for lake in sorted(g.lake.unique()):
            tr=g.lake.ne(lake).to_numpy();va=~tr
            f=loader.make_fold_features(x[tr],x[va],g.month[tr],g.month[va],8)
            p=loader.fold_predictions(f,y[tr],100.)
            from sklearn.preprocessing import StandardScaler
            sy=StandardScaler().fit(y[tr])
            for mode in ['mean','season','image','image_plus_season']:
                se=((sy.transform(p[mode])-sy.transform(y[va]))**2).mean(1)
                np.testing.assert_allclose(se,original.loc[g.group_id[va],f'err_{mode}'],rtol=1e-8,atol=1e-9)
    # Inner reliability is recomputed from outer-training arrays only.
    lake=sorted(groups.lake.unique())[0];tr=groups.lake.ne(lake).to_numpy()
    w,e=pipeline.reliability(X[tr],Y[tr],groups.lake.to_numpy()[tr])
    d=pd.read_csv(out/'14_reliability.csv');d=d[d.heldout_lake.eq(lake)].set_index('group_id').loc[groups.group_id[tr]]
    np.testing.assert_allclose(w,d.reliability,rtol=1e-9)
    np.testing.assert_allclose(e,d.inner_oof_mse,rtol=1e-9)
    result={'status':'passed','groups':len(groups),'lakes':6,'seeds':len(cfg['seeds']),
        'checkpoint_replays':6*len(cfg['seeds'])*4,'maximum_native_prediction_difference':replay_error,
        'baseline_recomputed':'both encoders, all six folds, four methods; matches saved Experiment 10',
        'reliability_recomputed':'first outer fold, every inner lake and all preprocessing',
        'official_validation_test':'not evaluated; no source images opened'}
    (out/'15_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();verify(a.repo,a.output)
