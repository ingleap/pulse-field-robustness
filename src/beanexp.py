"""beanexp: round-3 experiments (GPU). Every job writes one JSON result to Drive; finished jobs are skipped on re-run.

Inputs per bean (from round 2): crop512 (white-balanced RGBA), mask256, 4x4 mosaic of native-resolution tiles,
features.csv (shape / colour measurements). The network never sees the paper background: beans are composited
onto flat grey (except in the explicit background-only control and the background-swap robustness test).
"""
import os, io, json, time, math, zipfile, glob, random
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TEST_MODE = os.environ.get('BEAN_TEST') == '1'
CLASSES = ['black_chickpeas', 'chickpeas', 'matki', 'moong', 'rajma']
SPLITS = ['split_orig', 'split_day']
SHAPE_FREE = ['aspect', 'circularity', 'solidity', 'extent', 'eccentricity'] + [f'hu{i}' for i in range(1, 8)]
SIZE_ABS = ['area_px', 'perimeter_px', 'major_px', 'minor_px', 'eq_diam_px', 'rect_long_px', 'rect_short_px']
BACKBONES = {  # timm name, input size
    'resnet50': ('resnet50.a1_in1k', 224),
    'effnet_b0': ('efficientnet_b0.ra_in1k', 224),
    'dinov2_s': ('vit_small_patch14_dinov2.lvd142m', 224),
}
if TEST_MODE:
    BACKBONES = {'resnet50': ('resnet18', 64), 'effnet_b0': ('resnet18', 64), 'dinov2_s': ('resnet18', 64)}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- data
def unpack(r2_dir, local, subs=('crop512', 'mask256', 'tiles')):
    """Extract round-2 shard zips (and the patch zip, which overrides) to local disk."""
    mark = os.path.join(local, '.unpacked_' + '_'.join(subs))
    if os.path.exists(mark):
        return
    os.makedirs(local, exist_ok=True)
    zips = sorted(glob.glob(f'{r2_dir}/shards/shard_*.zip'))
    patch = f'{r2_dir}/shards/patch.zip'
    if os.path.exists(patch):
        zips.append(patch)
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.split('/')[0] in subs:
                    zf.extract(n, local)
    open(mark, 'w').close()


def load_table(r2_dir):
    f = pd.read_csv(f'{r2_dir}/features.csv', low_memory=False)
    p = f'{r2_dir}/shards/patch.csv'
    if os.path.exists(p):
        pt = pd.read_csv(p, low_memory=False)
        man_cols = [c for c in f.columns if c not in pt.columns]
        pt = f[['key'] + man_cols].merge(pt, on='key')
        f = pd.concat([f[~f.key.isin(pt.key)], pt], ignore_index=True)
    f = f[f.seg_ok == True].sort_values('key').reset_index(drop=True)
    f = f.copy()
    f['y'] = f.label.map({c: i for i, c in enumerate(CLASSES)})
    return f


def _img(path):
    return np.asarray(Image.open(path))


def build_arrays(tab, local, cache, size=224):
    """Composite-on-grey RGB at `size`, alpha at `size`, mask at 128. Cached as .npy on local disk."""
    os.makedirs(cache, exist_ok=True)
    fx, fa, fm = (f'{cache}/{n}_{size}.npy' for n in ('X', 'A', 'M'))
    if all(os.path.exists(p) for p in (fx, fa, fm)):
        return np.load(fx, mmap_mode='r'), np.load(fa, mmap_mode='r'), np.load(fm, mmap_mode='r')
    N = len(tab)
    X = np.zeros((N, size, size, 3), np.uint8); A = np.zeros((N, size, size), np.uint8); M = np.zeros((N, 128, 128), np.uint8)
    for i, k in enumerate(tab.key):
        im = Image.open(f'{local}/crop512/{k}.png').convert('RGBA').resize((size, size), Image.BILINEAR)
        rgba = np.asarray(im).astype(np.float32)
        a = rgba[..., 3:] / 255
        X[i] = (rgba[..., :3] * a + 128 * (1 - a)).round().astype(np.uint8)
        A[i] = rgba[..., 3].astype(np.uint8)
        M[i] = np.asarray(Image.open(f'{local}/mask256/{k}.png').convert('L').resize((128, 128), Image.BILINEAR))
    np.save(fx, X); np.save(fa, A); np.save(fm, M)
    return X, A, M


def build_rgba512(tab, local, cache):
    p = f'{cache}/RGBA512_grey.npy'
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    R = np.lib.format.open_memmap(p, mode='w+', dtype=np.uint8, shape=(len(tab), 512, 512, 4))
    for i, k in enumerate(tab.key):
        rgba = np.asarray(Image.open(f'{local}/crop512/{k}.png').convert('RGBA')).astype(np.float32)
        a = rgba[..., 3:] / 255
        R[i, ..., :3] = (rgba[..., :3] * a + 128 * (1 - a)).round()
        R[i, ..., 3] = rgba[..., 3]
    R.flush()
    return np.load(p, mmap_mode='r')


def build_tiles(tab, local, cache, tile=112):
    p = f'{cache}/T{tile}.npy'
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    T = np.lib.format.open_memmap(p, mode='w+', dtype=np.uint8, shape=(len(tab), 16, tile, tile, 3))
    for i, k in enumerate(tab.key):
        mo = Image.open(f'{local}/tiles/{k}.jpg').convert('RGB')
        mo = np.asarray(mo.resize((4 * tile, 4 * tile), Image.BILINEAR))
        T[i] = mo.reshape(4, tile, 4, tile, 3).transpose(0, 2, 1, 3, 4).reshape(16, tile, tile, 3)
    T.flush()
    return np.load(p, mmap_mode='r')


def build_bg_only(tab, r2_dir, local, cache, size=224):
    """Background-only images: raw crop with the bean (dilated mask) painted flat grey. Confound control."""
    p = f'{cache}/BG_{size}.npy'
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    unpack(r2_dir, local, subs=('crop512_raw',))
    import cv2
    B = np.zeros((len(tab), size, size, 3), np.uint8)
    k_ = np.ones((25, 25), np.uint8)
    for i, k in enumerate(tab.key):
        rgba = np.asarray(Image.open(f'{local}/crop512_raw/{k}.png').convert('RGBA')).copy()
        m = cv2.dilate((rgba[..., 3] > 10).astype(np.uint8), k_, iterations=2) > 0
        rgb = rgba[..., :3].copy(); rgb[m] = 128
        B[i] = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR))
    np.save(p, B)
    return np.load(p, mmap_mode='r')


# ---------------------------------------------------------------- augmentation (on GPU, per sample, no shear)
def gpu_aug(x, scale=(0.65, 1.15), trans=0.08, jitter=0.06, erase_p=0.3, colour=True, fill=None):
    """x: float [B,C,H,W] in 0..1. Channels 0-2 are RGB on a grey (0.5) background; an optional 4th channel is the
    alpha mask (background 0). Random rotation (0-360), flip, zoom (so apparent size carries no information), small
    shift, mild brightness/white-balance jitter, random erasing (partial bean). No shear."""
    B, C = x.shape[:2]
    d = x.device
    if fill is None:
        fill = [0.5] * min(C, 3) + [0.0] * max(0, C - 3)
    fv = torch.tensor(fill, device=d, dtype=x.dtype).view(1, C, 1, 1)
    ang = torch.rand(B, device=d) * 2 * math.pi
    s = torch.empty(B, device=d).uniform_(*scale)
    fl = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0)
    tx, ty = (torch.rand(2, B, device=d) * 2 - 1) * trans
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos * fl, -sin, tx], 1), torch.stack([sin * fl, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    y = F.grid_sample(x - fv, grid, padding_mode='zeros', align_corners=False) + fv
    if colour and C >= 3:
        gain = 1 + torch.randn(B, 3, 1, 1, device=d) * (jitter / 2)
        bri = 1 + (torch.rand(B, 1, 1, 1, device=d) * 2 - 1) * jitter
        rgb = (y[:, :3] - fv[:, :3]) * gain * bri + fv[:, :3]
        y = torch.cat([rgb, y[:, 3:]], 1).clamp(0, 1)
    if erase_p > 0:
        H, W = x.shape[-2:]
        for i in torch.nonzero(torch.rand(B) < erase_p).flatten().tolist():
            h, w = int(H * random.uniform(0.15, 0.35)), int(W * random.uniform(0.15, 0.35))
            y0, x0 = random.randint(0, H - h), random.randint(0, W - w)
            y[i, :, y0:y0 + h, x0:x0 + w] = fv[0]
    return y


def field_aug(x, p=0.85, grain_px=(28, 220), colour=True):
    """Simulate field photos on top of the usual augmentation: the grain is only 28-220 px across (phone far away,
    heaps), optional blur, sensor noise, and stronger exposure / colour / gamma shifts. x: [B,C,H,W] in 0..1 with the
    grain composited on grey 0.5; a 4th channel, if present, is the alpha mask and is degraded in resolution too."""
    B, C, H, W = x.shape
    out = x.clone()
    full = H / 1.16                    # grain width in the crop (8% margin each side)
    for i in range(B):
        if random.random() > p:
            continue
        w = math.exp(random.uniform(math.log(grain_px[0]), math.log(grain_px[1])))
        s = w / full
        if s < 0.97:
            h2, w2 = max(8, round(H * s)), max(8, round(W * s))
            xi = F.interpolate(out[i:i + 1], size=(h2, w2), mode='bilinear', align_corners=False, antialias=True)
            if random.random() < 0.4:
                xi = F.avg_pool2d(xi, 3, 1, 1, count_include_pad=False)
            out[i:i + 1] = F.interpolate(xi, size=(H, W), mode='bilinear', align_corners=False)
    if colour and C >= 3:
        region = (out[:, 3:4] > 0.5).float() if C >= 4 else ((out[:, :3] - 0.5).abs().sum(1, keepdim=True) > 0.03).float()
        rgb = out[:, :3].clamp(1e-4, 1)
        gamma = torch.exp(torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.25, 0.25))
        temp = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.10, 0.10)     # warm (+) / cool (-) light
        tint = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.03, 0.03)     # slight green / magenta
        gain = torch.cat([1 + temp, 1 + tint, 1 - temp], 1)
        bri = 1 + torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.3, 0.3)
        noise = torch.randn_like(rgb) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0, 0.03)
        j = (rgb ** gamma * gain * bri + noise).clamp(0, 1)
        out = torch.cat([rgb * (1 - region) + j * region, out[:, 3:]], 1)
    return out


def to_t(a, idx):
    """uint8 numpy [N,H,W,C] -> float tensor [B,C,H,W] on DEV."""
    t = torch.from_numpy(np.ascontiguousarray(a[idx])).to(DEV)
    if t.ndim == 3:
        t = t[..., None]
    return t.permute(0, 3, 1, 2).float() / 255


# ---------------------------------------------------------------- backbones / features
def make_backbone(name, num_classes=0):
    import timm
    tname, size = BACKBONES[name]
    kw = dict(pretrained=not TEST_MODE, num_classes=num_classes)
    if TEST_MODE:
        torch.manual_seed(0)   # random stand-in weights must be identical every time a backbone is built
    if 'dinov2' in tname:
        kw['img_size'] = size
    m = timm.create_model(tname, **kw)
    cfg = m.pretrained_cfg if hasattr(m, 'pretrained_cfg') else {}
    mean = torch.tensor(cfg.get('mean', (0.485, 0.456, 0.406)), device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get('std', (0.229, 0.224, 0.225)), device=DEV).view(1, 3, 1, 1)
    return m.to(DEV), size, mean, std


@torch.no_grad()
def extract(name, X, views, cache, tag, bs=64, aug_kw=None, chans_last=True, fieldaug=False):
    """Frozen features: view 0 = clean, views 1..K = random augmentations. Saved fp16 to `cache`."""
    p = f'{cache}/feat_{tag}_{name}_v{views}.npy'
    os.makedirs(cache, exist_ok=True)
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    m, size, mean, std = make_backbone(name); m.eval()
    N = len(X)
    out = None
    seed_all(123)
    for v in range(views + 1):
        for i in range(0, N, bs):
            idx = np.arange(i, min(N, i + bs))
            x = to_t(X, idx)
            if v > 0:
                x = gpu_aug(x, **(aug_kw or {}))
                if fieldaug:
                    x = field_aug(x)
            x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
            with torch.autocast('cuda', enabled=DEV == 'cuda'):
                f = m((x - mean) / std).float()
            if out is None:
                out = np.lib.format.open_memmap(p + '.tmp.npy', mode='w+', dtype=np.float16, shape=(views + 1, N, f.shape[1]))
            out[v, idx] = f.cpu().numpy().astype(np.float16)
    out.flush(); del out
    os.replace(p + '.tmp.npy', p)
    return np.load(p, mmap_mode='r')


@torch.no_grad()
def extract_tiles(name, T, views, cache, bs=256):
    """Tile features [V, N, 16, D]; views use 90-degree rotations/flips and mild colour jitter (texture is orientation-free)."""
    p = f'{cache}/tiles_{name}_v{views}.npy'
    os.makedirs(cache, exist_ok=True)
    if os.path.exists(p):
        return np.load(p, mmap_mode='r')
    m, size, mean, std = make_backbone(name); m.eval()
    N = T.shape[0]
    flat = T.reshape(N * 16, *T.shape[2:])
    out = None
    seed_all(321)
    for v in range(views + 1):
        for i in range(0, len(flat), bs):
            idx = np.arange(i, min(len(flat), i + bs))
            x = to_t(flat, idx)
            if v > 0:
                x = torch.rot90(x, k=v % 4, dims=(2, 3))
                if v % 2: x = x.flip(3)
                x = (x * (1 + torch.randn(len(idx), 3, 1, 1, device=DEV) * 0.03)).clamp(0, 1)
            x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
            with torch.autocast('cuda', enabled=DEV == 'cuda'):
                f = m((x - mean) / std).float()
            if out is None:
                out = np.lib.format.open_memmap(p + '.tmp.npy', mode='w+', dtype=np.float16, shape=(views + 1, N, 16, f.shape[1]))
            n_i, t_i = np.divmod(idx, 16)
            out[v, n_i, t_i] = f.cpu().numpy().astype(np.float16)
    out.flush(); del out
    os.replace(p + '.tmp.npy', p)
    return np.load(p, mmap_mode='r')


# ---------------------------------------------------------------- metrics
def metrics(y, p, prob=None, keys=None):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    out = {'acc': float(accuracy_score(y, p)), 'macro_f1': float(f1_score(y, p, average='macro')),
           'confusion': confusion_matrix(y, p, labels=range(len(CLASSES))).tolist(),
           'per_class_recall': {c: float(r['recall']) for c, r in classification_report(
               y, p, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0).items() if c in CLASSES}}
    if keys is not None:
        out['pred'] = {k: int(v) for k, v in zip(keys, p)}
    return out


def split_idx(tab, split):
    return {s: np.where(tab[split].values == s)[0] for s in ('train', 'val', 'test')}


# ---------------------------------------------------------------- 1) linear probe on frozen features
def run_probe(feats, tab, split, seed, epochs=60, lr=3e-3, wd=1e-3, keep=False):
    seed_all(seed)
    ix = split_idx(tab, split)
    y = torch.tensor(tab.y.values, device=DEV)
    Fv = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(DEV)  # [V,N,D]
    mu, sd = Fv[0, ix['train']].mean(0), Fv[0, ix['train']].std(0) + 1e-6
    Fv = (Fv - mu) / sd
    clf = nn.Linear(Fv.shape[-1], len(CLASSES)).to(DEV)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    tr = torch.tensor(ix['train'], device=DEV)
    best, best_state = -1, None
    for ep in range(epochs):
        clf.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            v = torch.randint(1 if Fv.shape[0] > 1 else 0, Fv.shape[0], (len(b),), device=DEV)
            loss = F.cross_entropy(clf(Fv[v, b]), y[b], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        clf.eval()
        with torch.no_grad():
            va = (clf(Fv[0, ix['val']]).argmax(1) == y[ix['val']]).float().mean().item()
        if va >= best:
            best, best_state = va, {k: v.clone() for k, v in clf.state_dict().items()}
    clf.load_state_dict(best_state)
    with torch.no_grad():
        p = clf(Fv[0, ix['test']]).argmax(1).cpu().numpy()
    out = {'val_acc': best, **metrics(tab.y.values[ix['test']], p, keys=tab.key.values[ix['test']])}
    if keep:
        out['_model'] = {'state': {k: v.cpu() for k, v in clf.state_dict().items()}, 'mu': mu.cpu(), 'sd': sd.cpu()}
    return out


# ---------------------------------------------------------------- 2) GrainNet replica (architecture from the draft)
class GrainNet(nn.Module):
    """Draft architecture: 512x512x4 input, RGB/alpha split, 3 conv blocks (32/64/128, 3x3, ReLU, BN, max-pool),
    global average pooling, dense 256 + dropout 0.4, softmax over 5 classes (Keras 'valid' padding)."""
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3), nn.ReLU(), nn.BatchNorm2d(o), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(4, 32), blk(32, 64), blk(64, 128))
        self.h = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, len(CLASSES)))
    def forward(self, x):
        return self.h(self.f(x).mean((2, 3)))


def run_grainnet(R, tab, split, seed, epochs, faithful, bs=16, patience=6, keep=False, fieldaug=False):
    """faithful=True reproduces the draft: 5 epochs, Adam 1e-4, augmentation applied to RGB only (alpha left
    unrotated). faithful=False: same network, augmentation applied to RGB and alpha together, up to 30 epochs
    with early stopping on validation accuracy."""
    seed_all(seed)
    ix = split_idx(tab, split)
    y = torch.tensor(tab.y.values, device=DEV)
    m = GrainNet().to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    S = R.shape[1] if not TEST_MODE else 64
    def batch(idx, train):
        x = to_t(R, idx)
        if TEST_MODE: x = F.interpolate(x, size=(S, S))
        if train:
            if faithful:
                rgb = gpu_aug(x[:, :3], scale=(0.9, 1.1), trans=0.1, jitter=0, erase_p=0, colour=False)
                x = torch.cat([rgb, x[:, 3:]], 1)
            else:
                x = gpu_aug(x, scale=(0.65, 1.15), erase_p=0.0)
                if fieldaug:
                    x = field_aug(x)
        return x
    def evaluate(idx):
        m.eval(); ps = []
        with torch.no_grad():
            for i in range(0, len(idx), 32):
                with torch.autocast('cuda', enabled=DEV == 'cuda'):
                    ps.append(m(batch(idx[i:i + 32], False)).argmax(1).cpu())
        return torch.cat(ps).numpy()
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(ix['train'])
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            with torch.autocast('cuda', enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(batch(b, True)), y[b])
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        va = float((evaluate(ix['val']) == tab.y.values[ix['val']]).mean())
        hist.append(va)
        if va > best:
            best, bad, best_state = va, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
        if not faithful and bad >= patience:
            break
    if not faithful:
        m.load_state_dict(best_state)
    p = evaluate(ix['test'])
    out = {'val_acc': best, 'epochs_run': len(hist), 'val_hist': hist,
           **metrics(tab.y.values[ix['test']], p, keys=tab.key.values[ix['test']])}
    if keep:
        out['_model'] = {'state': {k: v.cpu() for k, v in m.state_dict().items()}}
    return out


# ---------------------------------------------------------------- 3) fine-tune a pretrained CNN, with robustness tests
def textures(B, H, W, kind, gen=None):
    """Procedural backgrounds for the background-swap test (no downloads needed)."""
    d = DEV
    if kind == 'solid':
        return torch.rand(B, 3, 1, 1, device=d).expand(B, 3, H, W).clone()
    if kind == 'smooth':
        z = torch.rand(B, 3, 6, 6, device=d)
        return F.interpolate(z, size=(H, W), mode='bicubic', align_corners=False).clamp(0, 1)
    if kind == 'grainy':
        base = torch.rand(B, 3, 1, 1, device=d)
        n = torch.randn(B, 1, H, W, device=d) * 0.15
        n = F.avg_pool2d(n, 3, 1, 1) * 2
        return (base + n).clamp(0, 1)
    if kind == 'wood':
        yy = torch.linspace(0, 1, H, device=d).view(1, 1, H, 1)
        xx = torch.linspace(0, 1, W, device=d).view(1, 1, 1, W)
        f = torch.rand(B, 1, 1, 1, device=d) * 30 + 10
        ph = torch.rand(B, 1, 1, 1, device=d) * 6.28
        warp = F.interpolate(torch.rand(B, 1, 4, 4, device=d), size=(H, W), mode='bicubic', align_corners=False)
        g = 0.5 + 0.5 * torch.sin(f * (yy + 0.15 * warp) * 6.28 + ph)
        c1, c2 = torch.rand(B, 3, 1, 1, device=d) * 0.5 + 0.3, torch.rand(B, 3, 1, 1, device=d) * 0.4 + 0.1
        return (c1 * g + c2 * (1 - g)).expand(B, 3, H, W).clamp(0, 1)
    raise ValueError(kind)


TEX_KINDS = ['solid', 'smooth', 'grainy', 'wood']


def swap_bg(x, a, kinds=TEX_KINDS):
    """x: grey-composited RGB [B,3,H,W]; a: alpha [B,1,H,W]. Returns bean on a random procedural background."""
    B, _, H, W = x.shape
    k = random.choice(kinds)
    tex = textures(B, H, W, k)
    bean = (x - 0.5 * (1 - a)) / a.clamp(min=1e-3)
    return (bean * a + tex * (1 - a)).clamp(0, 1)


def shrink(x, a, factor):
    """Zoom out: the bean occupies `factor` of its usual width (grey padding)."""
    B, _, H, W = x.shape
    theta = torch.tensor([[1 / factor, 0, 0], [0, 1 / factor, 0]], device=x.device).repeat(B, 1, 1)
    g = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x - 0.5, g, padding_mode='zeros', align_corners=False) + 0.5


def run_finetune(X, A, tab, split, seed, backbone, epochs=15, bs=32, lr=3e-4, bg_aug=False, robust=False, input_=None, keep=False, fieldaug=False):
    seed_all(seed)
    ix = split_idx(tab, split)
    y = torch.tensor(tab.y.values, device=DEV)
    m, size, mean, std = make_backbone(backbone, num_classes=len(CLASSES))
    head = [p for n, p in m.named_parameters() if any(h in n for h in ('fc.', 'classifier.', 'head.'))]
    body = [p for n, p in m.named_parameters() if not any(h in n for h in ('fc.', 'classifier.', 'head.'))]
    opt = torch.optim.AdamW([{'params': body, 'lr': lr / 3}, {'params': head, 'lr': lr}], weight_decay=0.05)
    steps = epochs * math.ceil(len(ix['train']) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr / 3, lr], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    src = X if input_ is None else input_
    def prep(x):
        x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
        return (x - mean) / std
    def get(idx, train, cond='grey'):
        x = to_t(src, idx)
        a = to_t(A, idx) if A is not None else None
        if train:
            xa = gpu_aug(torch.cat([x, a], 1) if a is not None else x, erase_p=0.3)
            if fieldaug:
                xa = field_aug(xa)
            x = xa[:, :3]; a = xa[:, 3:] if a is not None else None
            if bg_aug and a is not None and random.random() < 0.7:
                x = swap_bg(x, a)
        else:
            if cond == 'bgswap':
                x = swap_bg(x, a)
            elif cond.startswith('shrink'):
                x = shrink(x, a, float(cond.split('_')[1]))
        return prep(x)
    def evaluate(idx, cond='grey', reps=1):
        m.eval(); ps = []
        with torch.no_grad():
            for r in range(reps):
                random.seed(1000 + r); torch.manual_seed(1000 + r)
                for i in range(0, len(idx), 64):
                    with torch.autocast('cuda', enabled=DEV == 'cuda'):
                        ps.append(m(get(idx[i:i + 64], False, cond)).argmax(1).cpu())
        return torch.cat(ps).numpy()
    best, best_state = -1, None
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(ix['train'])
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            with torch.autocast('cuda', enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(get(b, True)), y[b], label_smoothing=0.05)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        va = float((evaluate(ix['val']) == tab.y.values[ix['val']]).mean())
        if va >= best:
            best, best_state = va, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    te = ix['test']; yt = tab.y.values[te]
    out = {'val_acc': best, **metrics(yt, evaluate(te), keys=tab.key.values[te])}
    if robust:
        rob = {}
        for cond, reps in (('bgswap', 3), ('shrink_0.5', 1), ('shrink_0.75', 1)):
            p = evaluate(te, cond, reps)
            rob[cond] = metrics(np.tile(yt, reps), p)
            rob[cond].pop('confusion', None)
        out['robustness'] = rob
    if keep:
        out['_model'] = {'state': {k: v.cpu() for k, v in m.state_dict().items()}, 'backbone': backbone}
    return out


# ---------------------------------------------------------------- 4) multi-branch network
class MaskCNN(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        c = [1, 16, 32, 64, 128]
        self.f = nn.Sequential(*[nn.Sequential(nn.Conv2d(c[i], c[i + 1], 3, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.ReLU()) for i in range(4)])
        self.o = nn.Linear(128, d)
    def forward(self, m):
        return self.o(self.f(m).mean((2, 3)))


class GatedAttnPool(nn.Module):
    """Attention-based multiple-instance pooling over tiles (Ilse et al., 2018)."""
    def __init__(self, din, d=64, h=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(din, h), nn.ReLU())
        self.V, self.U, self.w = nn.Linear(h, 64), nn.Linear(h, 64), nn.Linear(64, 1)
        self.o = nn.Linear(h, d)
    def forward(self, t, valid):
        h = self.proj(t)
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        s = s.masked_fill(~valid, -1e4)
        w = torch.softmax(s, 1)
        return self.o((w.unsqueeze(-1) * h).sum(1)), w


def mlp(din, d=64, h=128, p=0.2):
    return nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, d))


class MultiBranch(nn.Module):
    def __init__(self, branches, dims, d=64, branch_drop=0.2):
        super().__init__()
        self.branches, self.bd = branches, branch_drop
        enc = {}
        if 'shape' in branches: enc['shape_cnn'] = MaskCNN(d); enc['shape_mlp'] = mlp(dims['shape'], d)
        if 'size' in branches: enc['size'] = mlp(dims['size'], d)
        if 'colour' in branches: enc['colour'] = mlp(dims['colour'], d)
        if 'macro' in branches: enc['macro'] = mlp(dims['macro'], d, h=256, p=0.3)
        if 'micro' in branches: enc['micro'] = GatedAttnPool(dims['micro'], d)
        self.enc = nn.ModuleDict(enc)
        self.aux = nn.ModuleDict({b: nn.Linear(d, len(CLASSES)) for b in branches})
        self.head = nn.Sequential(nn.Linear(d * len(branches), 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))
    def forward(self, inp):
        z = {}
        if 'shape' in self.branches: z['shape'] = self.enc['shape_cnn'](inp['mask']) + self.enc['shape_mlp'](inp['shape'])
        for b in ('size', 'colour', 'macro'):
            if b in self.branches: z[b] = self.enc[b](inp[b])
        if 'micro' in self.branches:
            z['micro'], _ = self.enc['micro'](inp['micro'], inp['tile_valid'])
            if 'micro_present' in inp:      # no tiles -> branch off, exactly as branch dropout does in training
                z['micro'] = z['micro'] * inp['micro_present'].float().unsqueeze(1)
        if self.training and self.bd > 0 and len(self.branches) > 1:
            B = next(iter(z.values())).shape[0]
            keep = (torch.rand(B, len(self.branches), device=DEV) > self.bd).float()
            keep[keep.sum(1) == 0, torch.randint(len(self.branches), (1,)).item()] = 1
            zs = [z[b] * keep[:, i:i + 1] for i, b in enumerate(self.branches)]
        else:
            zs = [z[b] for b in self.branches]
        return self.head(torch.cat(zs, 1)), {b: self.aux[b](z[b]) for b in self.branches}


def run_multibranch(tab, split, seed, branches, M, macro_feats, tile_feats, epochs=80, bs=64, lr=1e-3, aux_w=0.3, keep=False, fieldaug=False):
    seed_all(seed)
    ix = split_idx(tab, split)
    tr = ix['train']
    y = torch.tensor(tab.y.values, device=DEV)
    col_cols = [c for c in tab.columns if c.startswith('wb_') and 'lap_var' not in c and not c.startswith('wb_ref')]  # wb_ref = background colour: excluded
    stats = {}
    def zs(name, cols):
        a = tab[cols].fillna(0).values.astype(np.float32)
        mu, sd = a[tr].mean(0), a[tr].std(0) + 1e-6
        stats[name] = (cols, mu, sd)
        return torch.tensor((a - mu) / sd, device=DEV)
    data = {'shape': zs('shape', SHAPE_FREE), 'size': zs('size', SIZE_ABS), 'colour': zs('colour', col_cols)}
    Mt = torch.from_numpy(np.asarray(M)).to(DEV).unsqueeze(1)
    Mf = torch.from_numpy(np.asarray(macro_feats, dtype=np.float32)).to(DEV)
    stats['macro'] = (Mf[0, tr].mean(0).cpu(), Mf[0, tr].std(0).cpu() + 1e-6)
    Mf = (Mf - Mf[0, tr].mean(0)) / (Mf[0, tr].std(0) + 1e-6)
    Tf = torch.from_numpy(np.asarray(tile_feats, dtype=np.float32)).to(DEV)
    stats['micro'] = (Tf[0, tr].mean((0, 1)).cpu(), Tf[0, tr].std((0, 1)).cpu() + 1e-6)
    Tf = (Tf - Tf[0, tr].mean((0, 1))) / (Tf[0, tr].std((0, 1)) + 1e-6)
    ntile = torch.tensor(tab.n_tiles.fillna(0).values, device=DEV)
    tvalid = torch.arange(16, device=DEV)[None] < ntile[:, None]
    tvalid[ntile == 0, 0] = True
    dims = {'shape': len(SHAPE_FREE), 'size': len(SIZE_ABS), 'colour': len(col_cols), 'macro': Mf.shape[-1], 'micro': Tf.shape[-1]}
    model = MultiBranch(branches, dims).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    def inputs(idx, train):
        idx_t = torch.as_tensor(idx, device=DEV)
        d = {k: v[idx_t] for k, v in data.items()}
        m = Mt[idx_t].float() / 255
        if train:
            m = gpu_aug(m, scale=(0.85, 1.1), colour=False, erase_p=0, fill=[0.0])
            if fieldaug:
                m = field_aug(m, colour=False)
            v = torch.randint(1, Mf.shape[0], (len(idx),), device=DEV) if Mf.shape[0] > 1 else torch.zeros(len(idx), dtype=torch.long, device=DEV)
            vt = torch.randint(1, Tf.shape[0], (len(idx),), device=DEV) if Tf.shape[0] > 1 else torch.zeros(len(idx), dtype=torch.long, device=DEV)
            for k in ('shape', 'colour', 'size'):
                d[k] = d[k] + torch.randn_like(d[k]) * (0.15 if fieldaug else 0.05)
        else:
            v = vt = torch.zeros(len(idx), dtype=torch.long, device=DEV)
        present = ntile[idx_t] > 0
        if train and fieldaug:      # field grains are often too small for any texture tile
            present = present & (torch.rand(len(idx), device=DEV) > 0.5)
        d.update(mask=m, macro=Mf[v, idx_t], micro=Tf[vt, idx_t], tile_valid=tvalid[idx_t], micro_present=present)
        return d
    def evaluate(idx):
        model.eval()
        with torch.no_grad():
            out, aux = model(inputs(idx, False))
        return out.argmax(1).cpu().numpy(), {b: a.argmax(1).cpu().numpy() for b, a in aux.items()}
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            out, aux = model(inputs(b, True))
            loss = F.cross_entropy(out, y[b], label_smoothing=0.05) + aux_w * sum(F.cross_entropy(a, y[b]) for a in aux.values()) / len(aux)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        va = float((evaluate(ix['val'])[0] == tab.y.values[ix['val']]).mean())
        if va >= best:
            best, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p, aux = evaluate(ix['test'])
    yt = tab.y.values[ix['test']]
    out = {'val_acc': best, **metrics(yt, p, keys=tab.key.values[ix['test']])}
    out['aux_head_acc'] = {b: float((a == yt).mean()) for b, a in aux.items()}
    if keep:
        out['_model'] = {'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'branches': list(branches), 'dims': dims, 'stats': stats}
    return out


# ---------------------------------------------------------------- job queue
def job_list(fast=False):
    seeds5, seeds3 = ([0, 1, 2, 3, 4], [0, 1, 2]) if not fast else ([0], [0])
    J = []
    for sp in SPLITS:
        for bb in BACKBONES:
            for s in seeds5: J.append(dict(id=f'probe__{bb}__{sp}__s{s}', kind='probe', backbone=bb, split=sp, seed=s))
        for s in seeds5: J.append(dict(id=f'probe_bgonly__dinov2_s__{sp}__s{s}', kind='probe_bg', backbone='dinov2_s', split=sp, seed=s))
    full = ['shape', 'colour', 'macro', 'micro']
    variants = {'full': full, 'full+size': full + ['size']}
    variants.update({f'only_{b}': [b] for b in full + ['size']})
    variants.update({f'without_{b}': [x for x in full if x != b] for b in full})
    for sp in SPLITS:
        for s in seeds3:
            J.append(dict(id=f'mbv2__full__{sp}__s{s}', kind='mb', branches=full, split=sp, seed=s))
    for sp in SPLITS:
        for s in seeds3:
            J.append(dict(id=f'ft__effnet_b0__{sp}__s{s}', kind='ft', backbone='effnet_b0', split=sp, seed=s, robust=True))
    for sp in SPLITS:
        for s in seeds3:
            J.append(dict(id=f'grainnet_faithful__{sp}__s{s}', kind='grainnet', faithful=True, epochs=5, split=sp, seed=s))
            J.append(dict(id=f'grainnet_fixed__{sp}__s{s}', kind='grainnet', faithful=False, epochs=30, split=sp, seed=s))
    for sp in SPLITS:
        for s in seeds3:
            for v, br in variants.items():
                if v != 'full':
                    J.append(dict(id=f'mbv2__{v}__{sp}__s{s}', kind='mb', branches=br, split=sp, seed=s))
    for sp in SPLITS:
        for s in seeds3:
            J.append(dict(id=f'ft__resnet50__{sp}__s{s}', kind='ft', backbone='resnet50', split=sp, seed=s, robust=True))
    for s in seeds3:
        J.append(dict(id=f'ft_bgaug__effnet_b0__split_day__s{s}', kind='ft', backbone='effnet_b0', split='split_day', seed=s, robust=True, bg_aug=True))
    return J


class Context:
    """Lazily builds arrays and feature caches the first time a job needs them."""
    def __init__(self, r2_dir, local, cache, fcache, views=8, tile_views=3):
        self.r2, self.local, self.cache, self.fcache, self.views, self.tv = r2_dir, local, cache, fcache, views, tile_views
        self.tab = load_table(r2_dir)
        self._X = self._R = self._T = self._BG = None
        self._f = {}
    def XAM(self):
        if self._X is None:
            unpack(self.r2, self.local)
            self._X, self._A, self._M = build_arrays(self.tab, self.local, self.cache, 224 if not TEST_MODE else 64)
        return self._X, self._A, self._M
    def macro(self, bb, fieldaug=False):
        key = ('macro', bb, fieldaug)
        if key not in self._f:
            X, _, _ = self.XAM()
            self._f[key] = extract(bb, X, self.views, self.fcache, 'grey_fa' if fieldaug else 'grey', fieldaug=fieldaug)
        return self._f[key]
    def bg_feats(self, bb):
        if ('bg', bb) not in self._f:
            if self._BG is None:
                self._BG = build_bg_only(self.tab, self.r2, self.local, self.cache, 224 if not TEST_MODE else 64)
            self._f[('bg', bb)] = extract(bb, self._BG, 4, self.fcache, 'bgonly', aug_kw=dict(erase_p=0))
        return self._f[('bg', bb)]
    def tiles(self, bb='dinov2_s'):
        if ('tiles', bb) not in self._f:
            if self._T is None:
                unpack(self.r2, self.local)
                self._T = build_tiles(self.tab, self.local, self.cache, 112 if not TEST_MODE else 32)
            self._f[('tiles', bb)] = extract_tiles(bb, self._T, self.tv, self.fcache)
        return self._f[('tiles', bb)]
    def R512(self):
        if self._R is None:
            unpack(self.r2, self.local)
            self._R = build_rgba512(self.tab, self.local, self.cache)
        return self._R


def run_job(ctx, j):
    k = j['kind']
    if k == 'probe':
        return run_probe(ctx.macro(j['backbone']), ctx.tab, j['split'], j['seed'])
    if k == 'probe_bg':
        return run_probe(ctx.bg_feats(j['backbone']), ctx.tab, j['split'], j['seed'])
    if k == 'mb':
        _, _, M = ctx.XAM()
        return run_multibranch(ctx.tab, j['split'], j['seed'], j['branches'], M, ctx.macro('dinov2_s'), ctx.tiles('dinov2_s'),
                               epochs=80 if not TEST_MODE else 2)
    if k == 'ft':
        X, A, _ = ctx.XAM()
        return run_finetune(X, A, ctx.tab, j['split'], j['seed'], j['backbone'], epochs=15 if not TEST_MODE else 1,
                            bg_aug=j.get('bg_aug', False), robust=j.get('robust', False))
    if k == 'grainnet':
        return run_grainnet(ctx.R512(), ctx.tab, j['split'], j['seed'], j['epochs'] if not TEST_MODE else 1, j['faithful'])
    raise ValueError(k)


def run_all(ctx, jobs, res_dir, log=print):
    os.makedirs(res_dir, exist_ok=True)
    done = 0
    for n, j in enumerate(jobs):
        p = f"{res_dir}/{j['id']}.json"
        if os.path.exists(p):
            done += 1; continue
        t = time.time()
        r = run_job(ctx, j)
        r.update(job=j, seconds=time.time() - t, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                 gpu=torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu')
        json.dump(r, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
        done += 1
        log(f"[{done}/{len(jobs)}] {j['id']}: test acc {r['acc']:.3f}  ({r['seconds']:.0f}s)")


def summarise(res_dir):
    rows = []
    for p in glob.glob(f'{res_dir}/*.json'):
        r = json.load(open(p)); j = r['job']
        name = j['id'].rsplit('__s', 1)[0].rsplit('__', 1)[0]
        row = {'experiment': name, 'split': j['split'], 'seed': j['seed'], 'acc': r['acc'], 'macro_f1': r['macro_f1'],
               'val_acc': r.get('val_acc'), 'seconds': r['seconds']}
        for c, v in r['per_class_recall'].items(): row[f'recall_{c}'] = v
        for b, v in r.get('aux_head_acc', {}).items(): row[f'aux_{b}'] = v
        for cond, m in r.get('robustness', {}).items(): row[f'rob_{cond}_acc'] = m['acc']
        rows.append(row)
    d = pd.DataFrame(rows)
    if d.empty:
        return d, d
    num = [c for c in d.columns if c not in ('experiment', 'split', 'seed')]
    g = d.groupby(['experiment', 'split'])[num].agg(['mean', 'std', 'count'])
    g.columns = [f'{a}_{b}' for a, b in g.columns]
    return d, g.reset_index()
