"""Training and best-validation checkpoint selection."""
import copy,time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .settings import *
from .data import RandomWaterCrops
from .model import BloomUNet,initial_state
from .losses import bce_loss,bce_dice_loss,spatial_penalty
from .evaluation import *

def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

def fit(fold, method, lam, seed, epochs=16, warmup=0, use_target=False, run_dir=None, checkpoints=()):
    context, has_prior, edge_aware = METHODS[method]
    prior = has_prior and lam > 0
    in_ch = 2 * N_BANDS if context else N_BANDS
    loss_fn = bce_loss if LOSS_FAMILY[fold.split] == 'BCE' else bce_dice_loss
    torch.manual_seed(seed)
    model = BloomUNet(pretrained=False, in_ch=in_ch).to(DEVICE)
    model.load_state_dict(initial_state(seed, in_ch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history, best_f1, best_state, best_epoch = ([], -1.0, None, 0)
    checkpoint_rows, scored, eval_model = ([], {}, None)
    pin = DEVICE.type == 'cuda'
    resume_epoch=0
    resume_path=None if run_dir is None else run_dir/'last.pt'
    if resume_path is not None and resume_path.is_file():
        saved=torch.load(resume_path,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history,best_f1,best_state,best_epoch=saved['history'],saved['best_f1'],saved['best_state'],saved['best_epoch']
        checkpoint_rows,scored=saved.get('checkpoint_rows',[]),saved.get('scored',{})
        resume_epoch=saved['epoch'];torch.set_rng_state(saved['torch_rng'])
        if torch.cuda.is_available():torch.cuda.set_rng_state_all(saved['cuda_rng'])
    for epoch in range(resume_epoch+1,epochs+1):
        started = time.perf_counter()
        weight = lam * (min(1.0, epoch / warmup) if warmup else 1.0) if prior else 0.0
        labeled = RandomWaterCrops(fold, fold.scenes['train'], seed, epoch, context=context)
        loader = DataLoader(labeled, batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin, num_workers=0, generator=torch.Generator().manual_seed(seed + epoch))
        if use_target:
            unlabeled = RandomWaterCrops(fold, fold.target, seed, epoch, labeled=False, salt=7919, length=len(labeled), context=context)
            target_iter = iter(DataLoader(unlabeled, batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin, num_workers=0))
        model.train()
        totals = torch.zeros(3, device=DEVICE)
        for x, y, usable, labelled in loader:
            x, y, usable, labelled = [v.to(DEVICE, non_blocking=True) for v in (x, y, usable, labelled)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            base = loss_fn(logits, y, labelled)
            if not prior:
                spatial = logits.sum() * 0
            else:
                spatial = spatial_penalty(logits, x[:, :N_BANDS], usable, edge_aware, fold.sigma)
                if use_target:
                    xt, _, ut, _ = [v.to(DEVICE, non_blocking=True) for v in next(target_iter)]
                    set_bn_eval(model)
                    spatial_t = spatial_penalty(model(xt), xt[:, :N_BANDS], ut, edge_aware, fold.sigma)
                    model.train()
                    spatial = (spatial + spatial_t) / 2
                spatial = weight * spatial
            loss = base + spatial
            assert torch.isfinite(loss), 'Non-finite loss'
            loss.backward()
            optimizer.step()
            totals += torch.stack([loss.detach(), base.detach(), spatial.detach()])
        averages = (totals / len(loader)).cpu().tolist()
        row = {'epoch': epoch, 'spatial_weight': weight, 'train_loss': averages[0], 'train_base_loss': averages[1], 'train_spatial_loss': averages[2], **validate_full_scenes(model, fold)[0], 'epoch_seconds': time.perf_counter() - started}
        history.append(row)
        if row['val_macro_f1'] > best_f1:
            best_f1, best_epoch = (row['val_macro_f1'], epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in checkpoints:
            scored.setdefault(epoch, checkpoint_counts(model, fold))
            if best_epoch not in scored:
                eval_model = eval_model if eval_model is not None else copy.deepcopy(model)
                eval_model.load_state_dict(best_state)
                scored[best_epoch] = checkpoint_counts(eval_model, fold)
            for state, state_epoch in [('best_so_far', best_epoch), ('current', epoch)]:
                checkpoint_rows += [dict(checkpoint_epoch=epoch, state=state, state_epoch=state_epoch, state_val_macro_f1=history[state_epoch - 1]['val_macro_f1'], **r) for r in scored[state_epoch]]
        if resume_path is not None:
            atomic_checkpoint(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best_f1=best_f1,best_state=best_state,best_epoch=best_epoch,checkpoint_rows=checkpoint_rows,scored=scored,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),resume_path)
    model.load_state_dict(best_state)
    history = pd.DataFrame(history)
    if run_dir is not None:
        history.to_csv(run_dir / 'history.csv', index=False)
        if checkpoint_rows:
            pd.DataFrame(checkpoint_rows).to_csv(run_dir / 'checkpoints.csv', index=False)
    return (model, history)


def atomic_checkpoint(state,path):
    import os,shutil
    if shutil.disk_usage(path.parent).free < 512*2**20:raise RuntimeError('Insufficient disk space for a safe checkpoint')
    temp=path.with_name(path.name+'.tmp')
    try:
        with temp.open('wb') as file:
            torch.save(state,file);file.flush();os.fsync(file.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
