# Definitions extracted from source notebook cells 14 and 16.
# These are reference definitions, not the later all-split orchestration.
# Current batch controllers also require live perlake_fit and spatial_penalty.

import numpy as np

import rasterio

import torch.nn as nn

import torch.nn.functional as F

import matplotlib.pyplot as plt

from torchvision.models import resnet18, ResNet18_Weights

from torch.utils.data import Dataset, DataLoader

from tqdm.auto import tqdm

def load_clear_split(split):
    frame = clear.loc[clear['split'].eq(split)].sort_values(['date_utc', 'filename']).reset_index(drop=True)
    scenes = []
    for r in tqdm(frame.itertuples(index=False), total=len(frame), desc=f'Loading Clear Lake {split}', leave=False):
        with rasterio.open(r.tiff_path) as src:
            image = src.read(BAND_POSITIONS)
        with np.load(r.mask_path, allow_pickle=False) as z:
            usable = z['usable']
            masks = {tag: z[f'candidate_{tag}'] for tag in ('010', '040')}
        if image.shape[1:] != usable.shape or not usable.any():
            raise ValueError(f'Invalid image/mask pair: {r.filename}')
        anchors = np.flatnonzero(usable).astype(np.int32) if split == 'train' else None
        scenes.append((image, usable, masks, anchors))
    return scenes

def normalize_image(raw):
    x = (raw.astype(np.float32) / 10000 - band_mean) / band_std
    x[:, (raw == 65535).any(axis=0)] = 0
    return np.clip(x, -8, 8)

class RandomWaterCrops(Dataset):

    def __init__(self, scenes, tag, epoch):
        self.scenes, self.tag, self.epoch = (scenes, tag, epoch)

    def __len__(self):
        return len(self.scenes) * CROPS_PER_SCENE

    def __getitem__(self, index):
        scene_id, _ = divmod(index, CROPS_PER_SCENE)
        image, usable, masks, anchors = self.scenes[scene_id]
        h, w = usable.shape
        rng = np.random.default_rng([SEED, self.epoch, index])
        cy, cx = divmod(int(rng.choice(anchors)), w)
        y = int(np.clip(cy - PATCH_SIZE // 2, 0, h - PATCH_SIZE))
        x = int(np.clip(cx - PATCH_SIZE // 2, 0, w - PATCH_SIZE))
        sl = np.s_[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
        return (normalize_image(image[:, sl[0], sl[1]]), masks[self.tag][sl].astype(np.float32), usable[sl])

class UpBlock(nn.Module):

    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(incoming + skip, outgoing, 3, padding=1, bias=False), nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True), nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1))

class BloomUNet(nn.Module):

    def __init__(self, pretrained):
        super().__init__()
        e = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        stem = nn.Conv2d(6, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                stem.weight.zero_()
                stem.weight[:, 0].copy_(e.conv1.weight[:, 2])
                stem.weight[:, 1].copy_(e.conv1.weight[:, 1])
        self.stem = nn.Sequential(stem, e.bn1, e.relu)
        self.pool = e.maxpool
        self.enc1, self.enc2 = (e.layer1, e.layer2)
        self.enc3, self.enc4 = (e.layer3, e.layer4)
        self.up3 = UpBlock(512, 256, 128)
        self.up2 = UpBlock(128, 128, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = UpBlock(32, 64, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        s0 = self.stem(image)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.up3(self.enc4(s3), s3)
        z = self.up2(z, s2)
        z = self.up1(z, s1)
        z = self.up0(z, s0)
        return F.interpolate(self.head(z), size=image.shape[-2:], mode='bilinear', align_corners=False)[:, 0]

from IPython.display import display

def masked_loss(logits, target, usable):
    logits, target = (logits[usable], target[usable])
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + (1 - dice)

@torch.inference_mode()
def validate_full_scenes(model, scenes, tag):
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64, device=DEVICE)
    for image, usable, masks, _ in scenes:
        x = torch.from_numpy(normalize_image(image)[None]).to(DEVICE)
        v = torch.from_numpy(usable).to(DEVICE)
        target = torch.from_numpy(masks[tag]).to(DEVICE)[v]
        pred = model(x)[0][v].sigmoid() >= MODEL_PROB_CUTOFF
        counts += torch.bincount(2 * target.long() + pred.long(), minlength=4)
    tn, fp, fn, tp = counts.tolist()
    bloom_iou = tp / max(tp + fp + fn, 1)
    bloom_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    water_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    return {'val_macro_f1': (bloom_f1 + water_f1) / 2, 'val_bloom_iou': bloom_iou, 'val_predicted_positive_pct': 100 * (tp + fp) / max(tn + fp + fn + tp, 1), 'val_reference_positive_pct': 100 * (tp + fn) / max(tn + fp + fn + tp, 1)}

def atomic_save(state, path):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)

def fit_clear(tag):
    run_dir = RUNS / f'ndci_{tag}'
    run_dir.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = BloomUNet(pretrained=False).to(DEVICE)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    history = []
    last = run_dir / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
    best_f1 = max((r['val_macro_f1'] for r in history), default=-1.0)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        loader = DataLoader(RandomWaterCrops(train_scenes, tag, epoch), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=0, generator=torch.Generator().manual_seed(SEED + epoch))
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        for x, y, v in loader:
            x, y, v = (a.to(DEVICE, non_blocking=True) for a in (x, y, v))
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, v)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        scores = validate_full_scenes(model, val_scenes, tag)
        row = {'epoch': epoch, 'train_loss': float(loss_sum / len(loader)), **scores}
        history.append(row)
        if row['val_macro_f1'] > best_f1:
            best_f1 = row['val_macro_f1']
            atomic_save({'model': model.state_dict(), 'metrics': row}, run_dir / 'best.pt')
        atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history}, last)
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        print(f"NDCI {int(tag) / 100:.2f} | epoch {epoch:02d} | loss {row['train_loss']:.3f} | macro-F1 {row['val_macro_f1']:.3f} | IoU {row['val_bloom_iou']:.3f} | flagged {row['val_predicted_positive_pct']:.2f}% (reference {row['val_reference_positive_pct']:.2f}%)", flush=True)
    return pd.DataFrame(history)