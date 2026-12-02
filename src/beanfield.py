"""beanfield: round-4 pipeline for field photos collected with the app.

Every run picks up whatever is in wild_photos/ now; work already done (per photo) is skipped, so the same notebook
can be re-run as more sessions arrive.

  inventory()      walk wild_photos/<session>/<type>/<single|many>/, .../mixed/<counts>/, .../<extra>/
  assign_splits()  each SESSION is put in 'dev' or 'test' once, at random (about 30% test), and the choice is saved
                   in field_split.json so it never changes. Splitting by session, not by photo, matters: photos in
                   one session share plate, light and often the same heap, so a per-photo split leaks.
  Segmenter        Segment Anything (SAM ViT-B) automatic masks, or a simple classical fallback for testing
  detect_photo()   grain masks for one photo, filtered to compact grain-like blobs, saved per photo (.npz)
  grain_inputs()   one grain -> exactly the inputs the trained models saw (crop512 on grey, mask, shape and colour
                   descriptors, native-resolution tiles), under a chosen white-balance mode
  FieldModels      loads the models saved in round 4a and returns logits for a batch of grains
  summarise()      accuracy tables (single, many, mixed counts) by split, model and white-balance mode
"""
import os, re, json, glob, time, random, hashlib
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy import ndimage as ndi
import torch, torch.nn.functional as F
import beanexp as E
import beanprep as P

CLASSES = E.CLASSES
DEV = E.DEV
IMG_EXT = ('.jpg', '.jpeg', '.png')
MIX_RE = re.compile(r'(black_chickpeas|chickpeas|matki|moong|rajma)(\d+)')
WB_MODES = ('bg215', 'chroma', 'none')
MODEL_NAMES = ('probe_dinov2', 'ft_resnet50', 'ft_effnet_b0', 'grainnet', 'multibranch')


# ---------------------------------------------------------------- inventory and splits
def parse_session(s):
    p = s.split('_')
    d = {'date': p[0] if len(p) > 0 else '', 'collector': p[2] if len(p) > 2 else '',
         'place': p[3] if len(p) > 3 else '', 'light': '_'.join(p[4:]) if len(p) > 4 else ''}
    return d


def inventory(wild):
    rows = []
    for path in sorted(glob.glob(os.path.join(wild, '**', '*'), recursive=True)):
        if not path.lower().endswith(IMG_EXT) or not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, wild)
        parts = rel.split(os.sep)
        if len(parts) < 2:
            continue
        session, rest = parts[0], parts[1:-1]
        r = {'photo_id': hashlib.sha1(rel.encode()).hexdigest()[:12], 'path': path, 'rel': rel, 'session': session,
             'type': '', 'kind': '', 'mixture': '', 'extra': ''}
        if rest and rest[0] == 'mixed':
            r['kind'] = 'mixed'; r['mixture'] = rest[1] if len(rest) > 1 else ''
        elif len(rest) >= 2 and rest[0] in CLASSES and rest[1] in ('single', 'many'):
            r['type'], r['kind'] = rest[0], rest[1]
        else:
            r['kind'] = 'extra'; r['extra'] = '/'.join(rest)
        r.update(parse_session(session))
        counts = {c: 0 for c in CLASSES}
        for c, n in MIX_RE.findall(r['mixture']):
            counts[c] += int(n)
        r.update({f'n_{c}': counts[c] for c in CLASSES})
        r['n_total'] = sum(counts.values())
        r['excluded'] = 'test' in r['collector'].lower() or r['kind'] == 'extra'
        rows.append(r)
    return pd.DataFrame(rows)


def assign_splits(inv, split_file, test_frac=0.3, external_from=None, exclude_sessions=()):
    """Random, stable, session-level assignment. New sessions are assigned when first seen; old ones never change.
    Sessions dated on or after `external_from` (YYYYMMDD) go to 'external' and are never written to the split file;
    sessions in `exclude_sessions` are dropped."""
    inv = inv.copy()
    inv.loc[inv.session.isin(list(exclude_sessions)), 'excluded'] = True
    ext = (inv.date.astype(str) >= str(external_from)) if external_from else pd.Series(False, index=inv.index)
    d = json.load(open(split_file)) if os.path.exists(split_file) else {}
    sessions = sorted(inv.loc[~inv.excluded & ~ext, 'session'].unique())
    new = [s for s in sessions if s not in d]
    rng = random.SystemRandom()
    for s in new:
        d[s] = 'test' if rng.random() < test_frac else 'dev'
    have = lambda lab: any(d[s] == lab for s in sessions)
    if new and len(sessions) >= 2:
        if not have('test'):
            d[rng.choice(new)] = 'test'
        if not have('dev'):
            cand = [s for s in new if d[s] == 'test']
            if len(cand) > 1 or (cand and sum(d[s] == 'test' for s in sessions) > 1):
                d[rng.choice(cand)] = 'dev'
    if new:
        json.dump(d, open(split_file, 'w'), indent=1)
    inv['split'] = inv.session.map(d).fillna('excluded')
    inv.loc[ext, 'split'] = 'external'
    inv.loc[inv.excluded, 'split'] = 'excluded'
    return inv


def drop_exact_duplicates(inv, cache_file):
    """Byte-identical photos (same MD5) are kept once: the earliest file name in sorted order. Hashes are cached by
    path + size + mtime so that re-runs do not re-read every photo. Returns (inv with dup_of column, list of drops)."""
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    md5 = []
    for p in inv.path:
        st = os.stat(p); key = f'{p}|{st.st_size}|{int(st.st_mtime)}'
        if key not in cache:
            h = hashlib.md5()
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            cache[key] = h.hexdigest()
        md5.append(cache[key])
    json.dump(cache, open(cache_file, 'w'))
    inv = inv.copy(); inv['md5'] = md5
    # keep a copy in a labelled folder before one in an excluded folder ('other', test sessions), then by name
    inv = inv.assign(_o=inv.excluded.astype(int)).sort_values(['_o', 'rel']).drop(columns='_o').reset_index(drop=True)
    first = inv.groupby('md5').rel.transform('first')
    inv['dup_of'] = np.where(inv.rel != first, first, '')
    # the same file under two different labels: label unknown, drop every copy
    lab = inv.kind + '/' + inv.type.fillna('') + '/' + inv.mixture.fillna('')
    conflict = inv.assign(lab=lab)[~inv.excluded].groupby('md5').lab.transform('nunique') > 1
    inv['dup_reason'] = np.where(inv.dup_of != '', 'exact duplicate', '')
    inv.loc[conflict[conflict].index, 'dup_reason'] = 'same file under two labels'
    drop = inv.dup_reason != ''
    drops = inv.loc[drop & ~inv.excluded, ['rel', 'dup_of', 'dup_reason']].to_dict('records')
    inv.loc[drop, 'excluded'] = True
    return inv, drops


# ---------------------------------------------------------------- segmentation
SAM_URL = 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'


class Segmenter:
    """kind='sam' (default) or 'classic' (thresholding; only for testing without the SAM weights)."""
    def __init__(self, kind='sam', ckpt=None, side=1536):
        self.kind, self.side = kind, side
        if kind == 'sam':
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
            sam = sam_model_registry['vit_b'](checkpoint=ckpt).to(DEV)
            kw = dict(pred_iou_thresh=0.80, stability_score_thresh=0.88, min_mask_region_area=30)
            self.coarse = SamAutomaticMaskGenerator(sam, points_per_side=32, points_per_batch=128, **kw)
            self.fine = SamAutomaticMaskGenerator(sam, points_per_side=32, points_per_batch=128, crop_n_layers=1,
                                                  crop_n_points_downscale_factor=1, **kw)

    def __call__(self, small, fine=False):
        if self.kind == 'sam':
            with torch.inference_mode():
                out = (self.fine if fine else self.coarse).generate(small)
            return [(o['segmentation'], float(o['predicted_iou']) * float(o['stability_score'])) for o in out]
        return classic_masks(small)


def classic_masks(small):
    """Test-only stand-in for SAM: colour distance from the border colour, fixed threshold, closing, hole filling."""
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 2), cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    d = np.linalg.norm(lab - np.median(border, 0), axis=2)
    th = ndi.binary_closing(d > 14, iterations=3)
    th = ndi.binary_opening(ndi.binary_fill_holes(th), iterations=2)
    cc, n = ndi.label(th)
    return [(ndi.binary_fill_holes(cc == i), 0.9) for i in range(1, n + 1)]


def _geom(m):
    m8 = m.astype(np.uint8)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    a = cv2.contourArea(c)
    if a < 5:
        return None
    hull = cv2.contourArea(cv2.convexHull(c))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return {'solidity': a / max(hull, 1), 'aspect': max(w, h) / max(min(w, h), 1), 'n_parts': len(cnts)}


def geometric_candidates(masks, shape, rgb_small, min_px=60, max_frac=0.06, min_solidity=0.86, max_aspect=3.6):
    """Compact, single-piece, non-specular masks. Each gets a CONTRAST score: colour distance (CIELAB) between the
    mask and the visible background just around it (pixels not covered by any candidate). Plate reflections, scratches
    and dents score low because they look like the plate around them. In packed heaps there is no visible background
    around a grain; contrast is then NaN and the grain is not judged on it."""
    H, W = shape
    A = H * W
    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB).astype(np.float32)
    cand = []
    for m, q in masks:
        area = int(m.sum())
        if not (min_px <= area <= max_frac * A):
            continue
        g = _geom(m)
        if g is None or g['n_parts'] > 1 or g['solidity'] < min_solidity or g['aspect'] > max_aspect:
            continue
        sv, vv = hsv[..., 1][m].mean(), hsv[..., 2][m].mean()
        if vv > 235 and sv < 30:
            continue
        ys, xs = np.where(m)
        bb = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
        touches = bb[0] <= 1 or bb[1] <= 1 or bb[2] >= H - 1 or bb[3] >= W - 1
        cand.append({'m': m, 'area': area, 'bb': bb, 'q': q * g['solidity'], 'solidity': g['solidity'],
                     'aspect': g['aspect'], 'touches_border': bool(touches)})
    cover = np.zeros(shape, bool)
    for c in cand:
        cover |= c['m']
    for c in cand:
        r = max(3, int(round(0.35 * np.sqrt(c['area'] / np.pi))))
        y0, x0, y1, x1 = c['bb']
        Y0, X0, Y1, X1 = max(0, y0 - r - 1), max(0, x0 - r - 1), min(H, y1 + r + 1), min(W, x1 + r + 1)
        mm = c['m'][Y0:Y1, X0:X1]
        ring = ndi.binary_dilation(mm, iterations=r) & ~mm
        bgr = ring & ~cover[Y0:Y1, X0:X1]
        c['ring_bg_frac'] = float(bgr.sum() / max(ring.sum(), 1))
        if c['ring_bg_frac'] >= 0.25 and bgr.sum() >= 15:
            l = lab[Y0:Y1, X0:X1]
            c['contrast'] = float(np.linalg.norm(l[mm].mean(0) - l[bgr].mean(0)))
        else:
            c['contrast'] = float('nan')
    return cand


def select_grains(cand, min_contrast=0.0):
    """Contrast filter, then non-maximum suppression (overlap over the smaller mask), then size outliers."""
    keep = [c for c in cand if not (c['contrast'] == c['contrast'] and c['contrast'] < min_contrast)]
    keep.sort(key=lambda c: -c['q'])
    kept = []
    for c in keep:
        clash = False
        for k in kept:
            y0, x0 = max(c['bb'][0], k['bb'][0]), max(c['bb'][1], k['bb'][1])
            y1, x1 = min(c['bb'][2], k['bb'][2]), min(c['bb'][3], k['bb'][3])
            if y1 <= y0 or x1 <= x0:
                continue
            inter = np.logical_and(c['m'][y0:y1, x0:x1], k['m'][y0:y1, x0:x1]).sum()
            if inter / min(c['area'], k['area']) > 0.4:
                clash = True; break
        if not clash:
            kept.append(c)
    if len(kept) >= 4:
        # specks and merged clusters, judged against a HIGH percentile so many tiny false positives cannot pull the
        # reference down (with a median the real grains would be rejected as too big)
        ref = np.percentile([k['area'] for k in kept], 75)
        kept = [k for k in kept if ref / 15 <= k['area'] <= ref * 8]
    return kept


def detect_photo(rec, seg, det_dir, side_by_kind=None):
    """Runs SAM once per photo and caches every geometric candidate (mask at segmentation resolution, cropped to its
    box) with its contrast score. Selection is cheap and happens later (select_for_photo), so thresholds can be tuned
    without re-running SAM."""
    out = os.path.join(det_dir, rec['photo_id'] + '.npz')
    if os.path.exists(out):
        return out
    rgb = P.load_rgb(rec['path'])
    H, W = rgb.shape[:2]
    side = (side_by_kind or {}).get(rec['kind'], seg.side)
    s = side / max(H, W)
    small = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    t0 = time.time()
    raw = seg(small, fine=rec['kind'] == 'mixed')
    cand = geometric_candidates(raw, small.shape[:2], small)
    cover = np.zeros(small.shape[:2], bool)
    for m, _ in raw:
        if m.sum() < 0.06 * m.size:
            cover |= m
    cover = ndi.binary_dilation(cover, iterations=3)
    bg = small[~cover]
    bg_ref = np.median(bg, 0).astype(np.float32) if len(bg) > 500 else np.median(small.reshape(-1, 3), 0).astype(np.float32)
    packed, info = {}, []
    for i, c in enumerate(cand):
        y0, x0, y1, x1 = c['bb']
        packed[f'c{i}'] = np.packbits(c['m'][y0:y1, x0:x1])
        info.append({k: c[k] for k in ('area', 'bb', 'q', 'solidity', 'aspect', 'touches_border', 'contrast', 'ring_bg_frac')})
    meta = {'photo_id': rec['photo_id'], 'H': H, 'W': W, 's': s, 'small_hw': list(small.shape[:2]), 'n_raw': len(raw),
            'bg_ref': bg_ref.tolist(), 'bg_frac': float((~cover).mean()), 'seg_seconds': time.time() - t0, 'cand': info}
    np.savez_compressed(out + '.tmp.npz', meta=json.dumps(meta), **packed)
    os.replace(out + '.tmp.npz', out)
    return out


class CropMask:
    """A candidate mask stored only inside its bounding box. Slicing it like a full-frame mask, m[Y0:Y1, X0:X1],
    returns that window (zeros outside the box). Round 4b first kept a full-frame mask per candidate for every photo,
    so RAM grew with the number of photos (~0.1-0.5 GB per heap or mixed photo) and the Colab runtime died once the
    collection passed ~350 photos."""
    __slots__ = ('crop', 'bb', 'shape')

    def __init__(self, crop, bb, hw):
        self.crop, self.bb, self.shape = crop, tuple(bb), tuple(hw)

    def __getitem__(self, idx):
        ys, xs = idx
        Y0, Y1, _ = ys.indices(self.shape[0]); X0, X1, _ = xs.indices(self.shape[1])
        out = np.zeros((max(0, Y1 - Y0), max(0, X1 - X0)), bool)
        y0, x0, y1, x1 = self.bb
        a0, a1, b0, b1 = max(Y0, y0), min(Y1, y1), max(X0, x0), min(X1, x1)
        if a1 > a0 and b1 > b0:
            out[a0 - Y0:a1 - Y0, b0 - X0:b1 - X0] = self.crop[a0 - y0:a1 - y0, b0 - x0:b1 - x0]
        return out


def load_candidates(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    h, w = meta['small_hw']
    for i, c in enumerate(meta['cand']):
        y0, x0, y1, x1 = c['bb']
        mc = np.unpackbits(z[f'c{i}'])[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
        c['m'] = CropMask(mc, c['bb'], (h, w))
        if c['contrast'] is None:
            c['contrast'] = float('nan')
    return meta


def select_for_photo(rec, meta, min_contrast, max_many=60):
    """Final grains for one photo, with full-resolution masks (cropped to each grain's box)."""
    kept = select_grains(meta['cand'], min_contrast)
    if rec['kind'] == 'single' and kept:
        inner = [k for k in kept if not k['touches_border']] or kept
        kept = [max(inner, key=lambda k: k['q'])]
    elif rec['kind'] == 'many' and len(kept) > max_many:
        inner = [k for k in kept if not k['touches_border']]
        random.Random(rec['photo_id']).shuffle(inner)
        kept = inner[:max_many]
    s, H, W = meta['s'], meta['H'], meta['W']
    grains = []
    for k in kept:
        y0, x0, y1, x1 = k['bb']
        Y0, X0 = int(y0 / s), int(x0 / s)
        Y1, X1 = min(H, int(np.ceil(y1 / s))), min(W, int(np.ceil(x1 / s)))
        mc = k['m'][y0:y1, x0:x1].astype(np.float32)
        full = cv2.resize(cv2.GaussianBlur(mc, (0, 0), 0.7), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR) > 0.5
        full = ndi.binary_fill_holes(full)
        if full.sum() < 20:
            continue
        grains.append({'i': len(grains), 'box': [Y0, X0, Y1, X1], 'area_px': int(full.sum()), 'mask': full,
                       'touches_border': k['touches_border'], 'contrast': k['contrast'], 'q': k['q']})
    return {'photo_id': meta['photo_id'], 'H': H, 'W': W, 'n_raw': meta['n_raw'], 'n_cand': len(meta['cand']),
            'n_grains': len(grains), 'bg_ref': meta['bg_ref'], 'bg_frac': meta['bg_frac'],
            'seg_seconds': meta['seg_seconds'], 'grains': grains}


def tune_contrast(inv, metas, thresholds=(0, 4, 6, 8, 10, 12, 15, 18, 22, 26)):
    """On DEV mixed photos only: grains found away from the frame edge vs the logged total, for each threshold.
    The logged total is an upper bound when grains are cut off by the frame, so we look for where the count stops
    falling steeply rather than forcing an exact match."""
    rows = []
    d = inv[(inv.split == 'dev') & (inv.kind == 'mixed') & inv.photo_id.isin(metas)]
    for t in thresholds:
        n = [sum(not g['touches_border'] for g in select_grains(metas[p]['cand'], t)) for p in d.photo_id]
        rows.append({'min_contrast': t, 'mean_found': float(np.mean(n)) if n else np.nan,
                     'logged_total': float(d.n_total.mean()) if len(d) else np.nan,
                     'mean_abs_diff': float(np.mean(np.abs(np.array(n) - d.n_total.values))) if n else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- per-grain inputs (same as training)
def wb_gains(bg_ref, mode):
    bg_ref = np.maximum(np.asarray(bg_ref, np.float32), 1)
    if mode == 'bg215':
        return 215.0 / bg_ref               # background -> neutral 215 grey, as the paper was in training
    if mode == 'chroma':
        return bg_ref.mean() / bg_ref       # neutralise colour cast only, keep exposure
    return np.ones(3, np.float32)


def grain_inputs(rgb, g, gains, tile=112):
    Y0, X0, Y1, X1 = g['box']
    h, w = Y1 - Y0, X1 - X0
    pad = int(0.6 * max(h, w)) + 4
    H, W = rgb.shape[:2]
    y0, x0, y1, x1 = max(0, Y0 - pad), max(0, X0 - pad), min(H, Y1 + pad), min(W, X1 + pad)
    crop = np.clip(rgb[y0:y1, x0:x1].astype(np.float32) * gains, 0, 255).astype(np.uint8)
    mask = np.zeros(crop.shape[:2], np.uint8)
    mask[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = g['mask'].astype(np.uint8) * 255
    rgba, _ = P.crop_square(crop, mask, 512)
    im224 = np.asarray(Image.fromarray(rgba).resize((224, 224), Image.BILINEAR)).astype(np.float32)
    a = im224[..., 3:] / 255
    X = (im224[..., :3] * a + 128 * (1 - a)).round().astype(np.uint8)
    r = rgba.astype(np.float32); a5 = r[..., 3:] / 255
    R = np.dstack([(r[..., :3] * a5 + 128 * (1 - a5)).round(), r[..., 3]]).astype(np.uint8)
    m256 = cv2.resize(rgba[..., 3], (256, 256), interpolation=cv2.INTER_AREA)
    M = np.asarray(Image.fromarray(m256).resize((128, 128), Image.BILINEAR))
    sh = P.shape_size(mask)
    col = P.colour_stats(crop, mask, 'wb')
    tiles, nt = P.micro_tiles(crop, mask)
    mo = np.asarray(Image.fromarray(tiles).resize((4 * tile, 4 * tile), Image.BILINEAR))
    T = mo.reshape(4, tile, 4, tile, 3).transpose(0, 2, 1, 3, 4).reshape(16, tile, tile, 3)
    return {'X': X, 'R': R, 'M': M, 'shape': sh, 'colour': col, 'T': T, 'n_tiles': nt}


# ---------------------------------------------------------------- saved models
class FieldModels:
    """sets: {suffix: model_dir}. Models are named '<name><suffix>', e.g. 'probe_dinov2' and 'probe_dinov2+fa'."""
    def __init__(self, sets, names=MODEL_NAMES):
        if isinstance(sets, str):
            sets = {'': sets}
        self.m, self.meta, files = {}, {}, []
        self.dino, dsize, self.dmean, self.dstd = E.make_backbone('dinov2_s'); self.dino.eval(); self.dsize = dsize
        for suf, model_dir in sets.items():
          for base in names:
            n = base + suf
            p = f'{model_dir}/{base}.pt'
            if not os.path.exists(p):
                print('missing model', n); continue
            files.append((n, os.path.getmtime(p)))
            d = torch.load(p, map_location=DEV, weights_only=False)
            self.meta[n] = d
            if base == 'probe_dinov2':
                lin = torch.nn.Linear(d['state']['weight'].shape[1], len(CLASSES)).to(DEV); lin.load_state_dict(d['state'])
                self.m[n] = lin.eval()
            elif base.startswith('ft_'):
                net, size, mean, std = E.make_backbone(d['backbone'], num_classes=len(CLASSES))
                net.load_state_dict(d['state']); self.m[n] = (net.eval(), size, mean, std)
            elif base == 'grainnet':
                net = E.GrainNet().to(DEV); net.load_state_dict(d['state']); self.m[n] = net.eval()
            elif base == 'multibranch':
                net = E.MultiBranch(d['branches'], d['dims']).to(DEV); net.load_state_dict(d['state']); self.m[n] = net.eval()
        self.version = hashlib.sha1(json.dumps(sorted(files)).encode()).hexdigest()[:8]
        self.kind = {n: n.split('+')[0] for n in self.m}

    @torch.no_grad()
    def _dino(self, x):
        x = F.interpolate(x, size=(self.dsize, self.dsize), mode='bilinear', align_corners=False, antialias=True)
        with torch.autocast('cuda', enabled=DEV == 'cuda'):
            return self.dino((x - self.dmean) / self.dstd).float()

    @torch.no_grad()
    def predict(self, items, bs=32):
        """items: list of grain_inputs dicts. Returns {model: probabilities [N,5]}."""
        out = {n: [] for n in self.m}
        for i in range(0, len(items), bs):
            b = items[i:i + bs]
            X = torch.from_numpy(np.stack([t['X'] for t in b])).to(DEV).permute(0, 3, 1, 2).float() / 255
            fm = self._dino(X)
            ft_tiles = None
            R = None
            for n, base in self.kind.items():
                d = self.meta[n]
                if base == 'probe_dinov2':
                    out[n].append(self.m[n]((fm - d['mu'].to(DEV)) / d['sd'].to(DEV)).softmax(1).cpu())
                elif base.startswith('ft_'):
                    net, size, mean, std = self.m[n]
                    x = F.interpolate(X, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
                    with torch.autocast('cuda', enabled=DEV == 'cuda'):
                        out[n].append(net((x - mean) / std).float().softmax(1).cpu())
                elif base == 'grainnet':
                    if R is None:
                        R = torch.from_numpy(np.stack([t['R'] for t in b])).to(DEV).permute(0, 3, 1, 2).float() / 255
                        if E.TEST_MODE: R = F.interpolate(R, size=(64, 64))
                    with torch.autocast('cuda', enabled=DEV == 'cuda'):
                        out[n].append(self.m[n](R).float().softmax(1).cpu())
                elif base == 'multibranch':
                    st = d['stats']
                    inp = {}
                    for key, src in (('shape', 'shape'), ('size', 'shape'), ('colour', 'colour')):
                        cols, mu, sd = st[key]
                        a = np.array([[t[src].get(c, 0.0) for c in cols] for t in b], np.float32)
                        inp[key] = torch.from_numpy((a - mu) / sd).to(DEV)
                    inp['mask'] = torch.from_numpy(np.stack([t['M'] for t in b])).to(DEV).unsqueeze(1).float() / 255
                    inp['macro'] = (fm - st['macro'][0].to(DEV)) / st['macro'][1].to(DEV)
                    if ft_tiles is None:
                        T = torch.from_numpy(np.stack([t['T'] for t in b])).to(DEV)
                        ft_tiles = self._dino(T.reshape(-1, *T.shape[2:]).permute(0, 3, 1, 2).float() / 255).reshape(len(b), 16, -1)
                    inp['micro'] = (ft_tiles - st['micro'][0].to(DEV)) / st['micro'][1].to(DEV)
                    nt = torch.tensor([t['n_tiles'] for t in b], device=DEV)
                    tv = torch.arange(16, device=DEV)[None] < nt[:, None]
                    tv[nt == 0, 0] = True
                    inp['tile_valid'] = tv
                    inp['micro_present'] = nt > 0
                    logits, _ = self.m[n](inp)
                    out[n].append(logits.float().softmax(1).cpu())
        return {n: torch.cat(v).numpy() for n, v in out.items() if v}


def predict_photo(rec, det, models, pred_dir, modes=WB_MODES, tag=''):
    """Probabilities for every grain of one photo, every model and every white-balance mode; cached per photo."""
    out = os.path.join(pred_dir, f"{rec['photo_id']}__{models.version}{tag}.json")
    if os.path.exists(out):
        return json.load(open(out))
    res = {'photo_id': rec['photo_id'], 'grains': []}
    if det['n_grains']:
        rgb = P.load_rgb(rec['path'])
        for mode in modes:
            gains = wb_gains(det['bg_ref'], mode)
            items, ok = [], []
            for g in det['grains']:
                try:
                    items.append(grain_inputs(rgb, g, gains)); ok.append(g['i'])
                except Exception as e:
                    pass
            if not items:
                continue
            probs = models.predict(items)
            for j, gi in enumerate(ok):
                for n, pr in probs.items():
                    res['grains'].append({'i': gi, 'mode': mode, 'model': n, 'p': [round(float(v), 5) for v in pr[j]],
                                          'n_tiles': items[j]['n_tiles'], 'eq_diam_px': items[j]['shape']['eq_diam_px']})
    json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    return res


# ---------------------------------------------------------------- summaries
def grain_table(inv, preds, dets):
    rows = []
    for pid, r in preds.items():
        rec = inv.loc[inv.photo_id == pid].iloc[0]
        det = dets[pid]
        gmeta = {g['i']: g for g in det['grains']}
        for g in r['grains']:
            p = np.array(g['p'])
            rows.append({'photo_id': pid, 'session': rec.session, 'split': rec.split, 'light': rec.light, 'place': rec.place,
                         'kind': rec.kind, 'type': rec.type, 'grain': g['i'], 'mode': g['mode'], 'model': g['model'],
                         'pred': CLASSES[int(p.argmax())], 'conf': float(p.max()), 'n_tiles': g['n_tiles'],
                         'eq_diam_px': g['eq_diam_px'], 'touches_border': gmeta[g['i']]['touches_border']})
    return pd.DataFrame(rows)


def summarise(inv, gt, dets):
    """Returns dict of tables. single: photo accuracy; many: grain accuracy and majority-vote photo accuracy;
    mixed: count error against the logged counts, and detection count vs logged total."""
    T = {}
    s = gt[gt.kind == 'single'].copy()
    if len(s):
        s['correct'] = s.pred == s.type
        T['single'] = s.groupby(['split', 'model', 'mode']).correct.agg(['mean', 'count']).rename(columns={'mean': 'acc', 'count': 'photos'}).reset_index()
        T['single_by_type'] = s.groupby(['split', 'model', 'mode', 'type']).correct.mean().unstack('type').reset_index()
        T['single_by_session'] = s.groupby(['split', 'session', 'model', 'mode']).correct.mean().unstack('model').reset_index()
    m = gt[gt.kind == 'many'].copy()
    if len(m):
        m['correct'] = m.pred == m.type
        ga = m.groupby(['split', 'model', 'mode']).correct.mean().rename('grain_acc')
        vote = m.groupby(['split', 'model', 'mode', 'photo_id', 'type']).pred.agg(lambda x: x.value_counts().index[0]).reset_index()
        vote['correct'] = vote.pred == vote.type
        pa = vote.groupby(['split', 'model', 'mode']).correct.agg(['mean', 'count']).rename(columns={'mean': 'photo_vote_acc', 'count': 'photos'})
        T['many'] = pd.concat([ga, pa], axis=1).reset_index()
        T['many_by_type'] = m.groupby(['split', 'model', 'mode', 'type']).correct.mean().unstack('type').reset_index()
        T['many_confusion'] = pd.crosstab([m['model'], m['mode'], m['type']], m['pred'])
    x = gt[gt.kind == 'mixed']
    if len(x):
        rows = []
        for (pid, model, mode), d in x[~x.touches_border].groupby(['photo_id', 'model', 'mode']):
            rec = inv.loc[inv.photo_id == pid].iloc[0]
            truth = np.array([rec[f'n_{c}'] for c in CLASSES], float)
            pred = np.array([(d.pred == c).sum() for c in CLASSES], float)
            pt, pp = truth / max(truth.sum(), 1), pred / max(pred.sum(), 1)
            rows.append({'split': rec.split, 'model': model, 'mode': mode, 'photo_id': pid,
                         'logged_total': truth.sum(), 'detected': pred.sum(),
                         'count_mae_per_type': float(np.abs(pred - truth).mean()),
                         'composition_error': float(0.5 * np.abs(pp - pt).sum())})
        mx = pd.DataFrame(rows)
        T['mixed_photos'] = mx
        T['mixed'] = mx.groupby(['split', 'model', 'mode'])[['logged_total', 'detected', 'count_mae_per_type', 'composition_error']].mean().reset_index()
    det = pd.DataFrame([{'photo_id': k, 'n_grains': v['n_grains'], 'n_raw': v['n_raw'], 'bg_frac': v['bg_frac'],
                         'seg_seconds': v['seg_seconds']} for k, v in dets.items()]).merge(
        inv[['photo_id', 'session', 'split', 'kind', 'type', 'n_total']], on='photo_id')
    det['single_found'] = np.where(det.kind == 'single', det.n_grains == 1, np.nan)
    T['detection'] = det.groupby(['split', 'kind']).agg(photos=('photo_id', 'count'), mean_grains=('n_grains', 'mean'),
                                                       single_found=('single_found', 'mean'), logged_total=('n_total', 'mean'),
                                                       seg_seconds=('seg_seconds', 'mean')).reset_index()
    return T


# ---------------------------------------------------------------- visual QA
def qa_sheet(inv, dets, photo_ids, path, cell=360, cols=4):
    """Outlines of the detected grains on each photo (green = used, orange = touches the edge)."""
    tiles = []
    for pid in photo_ids:
        rec = inv.loc[inv.photo_id == pid].iloc[0]; det = dets[pid]
        rgb = P.load_rgb(rec['path']); H, W = rgb.shape[:2]; s = cell / max(H, W)
        sm = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA).copy()
        for g in det['grains']:
            Y0, X0, Y1, X1 = g['box']
            m = cv2.resize(g['mask'].astype(np.uint8), (max(1, round((X1 - X0) * s)), max(1, round((Y1 - Y0) * s))), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                c = c + np.array([[round(X0 * s), round(Y0 * s)]])
                cv2.drawContours(sm, [c], -1, (255, 140, 0) if g['touches_border'] else (0, 255, 0), 1)
        canvas = np.full((cell + 18, cell, 3), 30, np.uint8)
        canvas[18:18 + sm.shape[0], :sm.shape[1]] = sm
        label = f"{rec.session.split('_')[2] if '_' in rec.session else rec.session} {rec.kind} {rec.type or rec.mixture[:18]} n={det['n_grains']}"
        cv2.putText(canvas, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    if not tiles:
        return
    rows = [np.hstack(tiles[i:i + cols] + [np.full_like(tiles[0], 30)] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
    Image.fromarray(np.vstack(rows)).save(path, quality=85)


# ---------------------------------------------------------------- is the micro-texture branch reading camera distance?
def texture_scale_check(tab, macro_feats, tile_feats):
    """Cross-validated R^2 for predicting log grain size in pixels (a proxy for phone distance) from each feature set,
    after removing the class mean (so it measures distance information beyond what the class itself implies)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_score
    y = np.log(tab.eq_diam_px.values.astype(float))
    y = y - tab.groupby('label').eq_diam_px.transform(lambda v: np.log(v.astype(float)).mean()).values
    nt = tab.n_tiles.fillna(0).values.astype(int)
    tf = np.asarray(tile_feats[0], np.float32)
    valid = np.arange(16)[None] < nt[:, None]
    micro = (tf * valid[..., None]).sum(1) / np.maximum(valid.sum(1, keepdims=True), 1)
    macro = np.asarray(macro_feats[0], np.float32)
    rows = []
    for name, Xf in (('micro tiles (native resolution)', micro), ('macro (grain rescaled to 224 px)', macro)):
        sel = nt > 0 if 'micro' in name else np.ones(len(tab), bool)
        sc = cross_val_score(RidgeCV(alphas=np.logspace(-2, 4, 13)), Xf[sel], y[sel], cv=5, scoring='r2')
        rows.append({'features': name, 'beans': int(sel.sum()), 'R2_within_class_size': float(sc.mean()), 'sd': float(sc.std())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- diagnostics (dev only)
def by_size(gt, bins=(0, 60, 90, 130, 200, 1e9)):
    """Accuracy by grain size in pixels (equivalent diameter at full resolution), single + many photos."""
    d = gt[gt.kind.isin(['single', 'many'])].copy()
    d['correct'] = d.pred == d.type
    d['size_px'] = pd.cut(d.eq_diam_px, list(bins), labels=[f'{int(a)}-{int(b) if b < 1e8 else "+"}' for a, b in zip(bins[:-1], bins[1:])])
    t = d.groupby(['model', 'mode', 'size_px'], observed=True).correct.mean().unstack('size_px')
    n = d[(d.model == d.model.iloc[0]) & (d['mode'] == d['mode'].iloc[0])].groupby('size_px', observed=True).size()
    return t, n


def error_gallery(inv, gt, dets, path, model, mode, n=48, cell=112):
    """Crops of misclassified grains (dev): true -> predicted, as the model saw them (grey background)."""
    e = gt[(gt.model == model) & (gt['mode'] == mode) & (gt.kind.isin(['single', 'many'])) & (gt.pred != gt.type)]
    e = e.sample(min(n, len(e)), random_state=0) if len(e) else e
    tiles = []
    cache = {}
    for _, r in e.iterrows():
        rec = inv.loc[inv.photo_id == r.photo_id].iloc[0]
        if r.photo_id not in cache:
            cache = {r.photo_id: P.load_rgb(rec['path'])}
        det = dets[r.photo_id]; g = [x for x in det['grains'] if x['i'] == r.grain][0]
        t = grain_inputs(cache[r.photo_id], g, wb_gains(det['bg_ref'], mode))
        im = cv2.resize(t['X'], (cell, cell))
        c = np.full((cell + 22, cell, 3), 30, np.uint8); c[22:] = im
        cv2.putText(c, f"{r.type[:6]}>{r.pred[:6]}", (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c, f"{int(r.eq_diam_px)}px {r.conf:.2f}", (2, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(c)
    if not tiles:
        return 0
    cols = 8
    rows = [np.hstack(tiles[i:i + cols] + [np.full_like(tiles[0], 30)] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
    Image.fromarray(np.vstack(rows)).save(path, quality=90)
    return len(tiles)
