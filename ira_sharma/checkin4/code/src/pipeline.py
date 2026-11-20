"""Portable experiment queue with immutable run configurations and resumable training."""
from pathlib import Path
import hashlib,json,os,gc

def run(config_path,data_root,output_root,device=None,execute=False):
    cfg=json.loads(Path(config_path).read_text())
    jobs=cfg['jobs']
    print(f"{cfg['name']}: {len(jobs)} requested training runs")
    if not execute:
        print('Plan only. Add --execute to train. No data or model was loaded.')
        return
    os.environ['BLOOMWATCH_DATA']=str(Path(data_root).resolve())
    os.environ['BLOOMWATCH_OUT']=str(Path(output_root).resolve())
    if device:os.environ['BLOOMWATCH_DEVICE']=device
    import pandas as pd
    import torch
    from . import settings
    from .data import Fold,load_manifests,mask_gate,SCENES
    from .training import fit,atomic_checkpoint
    from .evaluation import test_full_scenes,summarize
    folds=load_manifests()
    if len(folds)!=15:raise ValueError('Expected the 15 frozen fold manifests')
    mask_gate(folds)
    code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    output=Path(output_root);output.mkdir(parents=True,exist_ok=True)
    active=None;fold=None
    for i,job in enumerate(jobs,1):
        settings.LOSS_FAMILY[job['split']]=job['loss_family']
        key=(job['split'],job['lake'],job['condition'])
        if key!=active:
            del fold;gc.collect();SCENES.clear()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            fold=Fold(job['split'],job['lake'],folds[(job['split'],job['lake'])],condition=job['condition']);active=key
        manifest_hash=fold.signature
        fingerprint=hashlib.sha256(json.dumps(dict(job=job,code_hash=code_hash,manifest_hash=manifest_hash),sort_keys=True).encode()).hexdigest()
        run_dir=output/job['split']/job['lake']/job['condition']/job['loss_family'].replace('+','_')/f"{job['method']}_lambda{job['lambda']:g}_seed{job['seed']}_epochs{job['epochs']}"
        run_dir.mkdir(parents=True,exist_ok=True)
        record=run_dir/'config.json';payload=dict(fingerprint=fingerprint,job=job,manifest_hash=manifest_hash,code_hash=code_hash)
        if record.exists() and json.loads(record.read_text())!=payload:raise RuntimeError(f'Configuration mismatch: {run_dir}')
        record.write_text(json.dumps(payload,indent=2))
        if (run_dir/'summary.json').exists() and (run_dir/'test_per_scene.csv').exists():
            print(f'{i}/{len(jobs)} reusing completed run: {run_dir}');continue
        print(f'{i}/{len(jobs)} training: {run_dir}',flush=True)
        model,history=fit(fold,job['method'],job['lambda'],job['seed'],epochs=job['epochs'],run_dir=run_dir,checkpoints=tuple(job.get('checkpoints',[])))
        best=history.loc[history.val_macro_f1.idxmax()]
        meta={**job,'spatial_lambda':job['lambda'],'ndci_cutoff':0.10,'best_epoch':int(best.epoch),'val_macro_f1':float(best.val_macro_f1),'val_bloom_iou':float(best.val_bloom_iou),'fingerprint':fingerprint}
        scenes,_=test_full_scenes(model,fold,meta,{'fixed_0.50':0.50})
        scenes.to_csv(run_dir/'test_per_scene.csv',index=False)
        summary={**meta,**summarize(scenes)[0]}
        atomic_checkpoint({'model':model.state_dict(),'metrics':summary},run_dir/'best.pt')
        (run_dir/'summary.json').write_text(json.dumps(summary,indent=2))
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    rows=[json.loads(p.read_text()) for p in output.rglob('summary.json')]
    pd.DataFrame(rows).to_csv(output/'run_summary.csv',index=False)
