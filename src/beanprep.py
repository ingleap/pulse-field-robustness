"""beanprep: one class-agnostic preprocessing pipeline for single-bean photos on a white background.

Per photo: EXIF-orient -> rough classical localisation -> U2-Net (rembg) mask on a crop around the bean
-> hole filling -> white balance from the background ring -> outputs:
  crop512  : 512x512 RGBA, white-balanced, bean centred (alpha = mask)
  mask256  : 256x256 binary silhouette (shape branch)
  tiles    : up to 16 native-resolution 128x128 tiles fully inside the bean, as a 4x4 mosaic (micro-texture branch)
  features : shape/size measurements, colour statistics (WB and raw), background statistics (confound control)
"""
import os, io, cv2, numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

WORK = 768
_SESS = {}


def _session(name='u2net'):
    if name not in _SESS:
        import onnxruntime as ort
        from rembg import new_session
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get('BEAN_THREADS', '1'))
        so.inter_op_num_threads = 1
        _SESS[name] = new_session(name, sess_opts=so)
    return _SESS[name]


def load_rgb(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


def _bg_poly(lab):
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.stack([np.ones_like(xx), xx / w, yy / h, (xx / w) ** 2, (yy / h) ** 2, xx * yy / (w * h)], -1).reshape(-1, 6).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    L = lab[..., 0]
    bgm = (L > np.percentile(L, 30)) & (chroma < np.percentile(chroma, 70))
    for _ in range(3):
        sel = bgm.reshape(-1)
        coef = [np.linalg.lstsq(X[sel], lab[..., c].reshape(-1)[sel], rcond=None)[0] for c in range(3)]
        bg = np.stack([(X @ coef[c]).reshape(h, w) for c in range(3)], -1)
        d = lab - bg
        dist = np.sqrt((d[..., 0] * 0.5) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
        bgm = dist < max(4.0, np.percentile(dist[bgm], 95))
    return bg


def rough_mask(small):
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    d = lab - _bg_poly(lab)
    score = cv2.GaussianBlur(np.maximum(np.hypot(d[..., 1], d[..., 2]) * 1.6, np.clip(-d[..., 0], 0, None) * 0.8)
                             + 0.25 * np.abs(d[..., 0]), (0, 0), 1.2)
    t, _ = cv2.threshold(np.clip(score * 4, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ndi.binary_opening(score > max(t / 4.0, 6.0), iterations=1)
    cc, n = ndi.label(m)
    if n == 0:
        return None
    sizes = ndi.sum(m, cc, range(1, n + 1))
    border = set(np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]])) - {0}
    order = np.argsort(-sizes)
    k = next((i + 1 for i in order if (i + 1) not in border), order[0] + 1)
    return ndi.binary_fill_holes(ndi.binary_closing(cc == k, np.ones((5, 5)), iterations=2))


def segment(rgb, model='u2net', ctxs=(1.8, 2.8, 4.0)):
    """Rough classical localisation, then U2-Net on a square window around the bean.
    If the U2-Net mask touches an inner edge of the window (bean larger than the rough guess, e.g. pale chickpeas),
    the window is enlarged and the step repeated."""
    from rembg import remove
    H, W = rgb.shape[:2]
    s = WORK / max(H, W)
    small = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    rm = rough_mask(small)
    if rm is None:
        return None, {'seg_ok': False, 'seg_note': 'nothing_found'}
    ys, xs = np.where(rm)
    ys, xs = ys / s, xs / s
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    ext = max(ys.max() - ys.min(), xs.max() - xs.min())
    prev_area = 0.0
    for tries, ctx in enumerate(ctxs):
        side = max(int(ext * ctx), int(0.12 * min(H, W)))
        y0, x0 = int(max(0, cy - side / 2)), int(max(0, cx - side / 2))
        y1, x1 = int(min(H, y0 + side)), int(min(W, x0 + side))
        crop = rgb[y0:y1, x0:x1]
        c = cv2.resize(crop, (640, max(1, int(640 * crop.shape[0] / crop.shape[1]))), interpolation=cv2.INTER_AREA)
        a = np.asarray(remove(Image.fromarray(c), session=_session(model), only_mask=True, post_process_mask=False)) > 127
        cc, n = ndi.label(a)
        if n == 0:
            continue
        m = ndi.binary_fill_holes(cc == (np.argmax(ndi.sum(a, cc, range(1, n + 1))) + 1))
        clipped = (y0 > 0 and m[0].any()) or (y1 < H and m[-1].any()) or (x0 > 0 and m[:, 0].any()) or (x1 < W and m[:, -1].any())
        # the rough mask under-estimates pale beans but should lie mostly inside the true bean
        rmw = cv2.resize(cv2.resize(rm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1],
                         m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        covers = (m & rmw).sum() / max(rmw.sum(), 1)
        too_full = m.mean() > 0.55
        edge_clip = bool(clipped)
        clipped = bool(edge_clip or too_full or covers < 0.8)
        area_now = float(m.mean() * (y1 - y0) * (x1 - x0))
        stable = tries > 0 and abs(area_now - prev_area) / max(prev_area, 1) < 0.05 and not edge_clip
        if not clipped or stable:
            clipped = edge_clip
            break
        prev_area = area_now
    else:
        if n == 0:
            return None, {'seg_ok': False, 'seg_note': 'model_empty'}
    soft = cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = (soft > 0.5) * 255
    rm_full = cv2.resize(rm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    fb = full > 0
    if fb.sum() < 50:
        return None, {'seg_ok': False, 'seg_note': 'mask_too_small'}
    iou = float((fb & rm_full).sum() / max((fb | rm_full).sum(), 1))
    touches = bool(fb[0].any() or fb[-1].any() or fb[:, 0].any() or fb[:, -1].any())
    return full, {'seg_ok': True, 'seg_note': '', 'iou_vs_rough': iou, 'touches_border': touches,
                  'area_frac': float(fb.mean()), 'window_tries': tries + 1, 'window_clipped': bool(clipped)}


def _rings(mask, scale_to=WORK):
    H, W = mask.shape
    s = scale_to / max(H, W)
    ms = cv2.resize(mask, (round(W * s), round(H * s)), interpolation=cv2.INTER_NEAREST) > 0
    near = ndi.binary_dilation(ms, iterations=int(0.06 * scale_to))
    far = ndi.binary_dilation(ms, iterations=int(0.20 * scale_to))
    return ms, far & ~near, ~far, s


def white_balance(rgb, mask, target=215.0):
    ms, ring, outer, s = _rings(mask)
    small = cv2.resize(rgb, ms.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = np.median(small[ring], axis=0) if ring.sum() > 500 else np.median(small[~ms], axis=0)
    gains = target / np.maximum(ref, 1)
    return np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8), ref, small, ring, outer


def background_stats(small, ring, outer):
    """Statistics of the empty background only (bean excluded). Used for the date/lighting confound test."""
    out = {}
    lab = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    for name, reg in (('ring', ring), ('outer', outer)):
        if reg.sum() < 100:
            reg = ring
        for i, ch in enumerate('RGB'):
            out[f'bg_{name}_{ch}_mean'] = float(small[..., i][reg].mean())
            out[f'bg_{name}_{ch}_std'] = float(small[..., i][reg].std())
        for i, ch in enumerate(('L', 'a', 'b')):
            out[f'bg_{name}_{ch}_mean'] = float(lab[..., i][reg].mean())
    g = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    out['bg_outer_sharpness'] = float(lap[outer].var()) if outer.sum() > 100 else float(lap[ring].var())
    # illumination gradient across the frame (left-right, top-bottom) on outer background
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    sel = outer if outer.sum() > 100 else ring
    A = np.c_[np.ones(sel.sum()), xx[sel] / g.shape[1], yy[sel] / g.shape[0]]
    coef = np.linalg.lstsq(A, g[sel], rcond=None)[0]
    out['bg_grad_x'], out['bg_grad_y'] = float(coef[1]), float(coef[2])
    return out


def shape_size(mask):
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c)); per = float(cv2.arcLength(c, True))
    ha = float(cv2.contourArea(cv2.convexHull(c)))
    if len(c) >= 5:
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
    else:
        (cx, cy), (a, b), ang = cv2.minAreaRect(c)
    major, minor = max(a, b), min(a, b)
    (rx, ry), (rw, rh), _ = cv2.minAreaRect(c)
    hu = cv2.HuMoments(cv2.moments(c)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    d = {'area_px': area, 'perimeter_px': per, 'major_px': major, 'minor_px': minor,
         'eq_diam_px': float(np.sqrt(4 * area / np.pi)), 'rect_long_px': float(max(rw, rh)), 'rect_short_px': float(min(rw, rh)),
         'aspect': major / max(minor, 1), 'circularity': 4 * np.pi * area / max(per ** 2, 1),
         'solidity': area / max(ha, 1), 'extent': area / max(rw * rh, 1),
         'eccentricity': float(np.sqrt(max(0, 1 - (minor / max(major, 1)) ** 2))),
         'centroid_x': cx / m.shape[1], 'centroid_y': cy / m.shape[0]}
    d.update({f'hu{i+1}': float(v) for i, v in enumerate(hu)})
    return d


def colour_stats(rgb, mask, prefix):
    s = 640 / max(mask.shape)
    sm = cv2.resize(rgb, (round(mask.shape[1] * s), round(mask.shape[0] * s)), interpolation=cv2.INTER_AREA)
    mm = cv2.resize(mask, sm.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    mm = ndi.binary_erosion(mm, iterations=2) if mm.sum() > 400 else mm
    out = {}
    spaces = {'RGB': sm, 'LAB': cv2.cvtColor(sm, cv2.COLOR_RGB2LAB), 'HSV': cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)}
    for sp, im in spaces.items():
        px = im[mm].astype(np.float32)
        for i in range(3):
            v = px[:, i]
            out[f'{prefix}_{sp}{i}_mean'] = float(v.mean()); out[f'{prefix}_{sp}{i}_std'] = float(v.std())
            for q in (10, 50, 90):
                out[f'{prefix}_{sp}{i}_p{q}'] = float(np.percentile(v, q))
    lab = spaces['LAB'][mm]
    ha, _, _ = np.histogram2d(lab[:, 1], lab[:, 2], bins=8, range=[[80, 200], [80, 200]])
    ha = (ha / max(ha.sum(), 1)).ravel()
    out.update({f'{prefix}_ab_hist{i}': float(v) for i, v in enumerate(ha)})
    hl, _ = np.histogram(lab[:, 0], bins=8, range=(0, 255))
    hl = hl / max(hl.sum(), 1)
    out.update({f'{prefix}_L_hist{i}': float(v) for i, v in enumerate(hl)})
    g = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out[f'{prefix}_lap_var'] = float(cv2.Laplacian(g, cv2.CV_32F)[mm].var())
    out[f'{prefix}_specular_frac'] = float((spaces['HSV'][..., 2][mm] > 245).mean())
    return out


def crop_square(rgb, mask, out=512, margin=0.08):
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * margin)) + 2
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    rgbp = cv2.copyMakeBorder(rgb, side, side, side, side, cv2.BORDER_REFLECT)
    mp = cv2.copyMakeBorder(mask, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    ys0, xs0 = cy - side // 2 + side, cx - side // 2 + side
    c_rgb = cv2.resize(rgbp[ys0:ys0 + side, xs0:xs0 + side], (out, out), interpolation=cv2.INTER_AREA)
    c_m = cv2.resize(mp[ys0:ys0 + side, xs0:xs0 + side], (out, out), interpolation=cv2.INTER_AREA)
    return np.dstack([c_rgb, c_m]), side


def micro_tiles(rgb, mask, tile=128, n=16, seed=0):
    """Native-resolution tiles lying fully inside the bean (eroded mask), spread over the bean, as a 4x4 mosaic."""
    m = mask > 0
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    ok = dist > tile / 2 * 1.42
    ys, xs = np.where(ok)
    mosaic = np.zeros((4 * tile, 4 * tile, 3), np.uint8)
    if len(ys) == 0:
        return mosaic, 0
    rng = np.random.default_rng(seed)
    # farthest-point style spread: random start, then greedily pick far points (on a subsample)
    idx = rng.choice(len(ys), size=min(4000, len(ys)), replace=False)
    pts = np.c_[ys[idx], xs[idx]].astype(np.float32)
    chosen = [pts[rng.integers(len(pts))]]
    dmin = np.linalg.norm(pts - chosen[0], axis=1)
    while len(chosen) < n:
        j = int(np.argmax(dmin))
        if dmin[j] < tile * 0.5:
            break
        chosen.append(pts[j]); dmin = np.minimum(dmin, np.linalg.norm(pts - pts[j], axis=1))
    for k, (cy, cx) in enumerate(chosen[:n]):
        cy, cx = int(cy), int(cx)
        t = rgb[cy - tile // 2:cy + tile // 2, cx - tile // 2:cx + tile // 2]
        if t.shape[:2] == (tile, tile):
            r, c = divmod(k, 4)
            mosaic[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t
    return mosaic, len(chosen[:n])


def process(path, out_dir, key):
    """Full per-image pipeline. Writes images under out_dir and returns a feature dict."""
    rgb = load_rgb(path)
    H, W = rgb.shape[:2]
    rec = {'key': key, 'H': H, 'W': W}
    mask, info = segment(rgb)
    rec.update(info)
    if mask is None:
        return rec
    wb, ref, small, ring, outer = white_balance(rgb, mask)
    rec.update({'wb_ref_R': float(ref[0]), 'wb_ref_G': float(ref[1]), 'wb_ref_B': float(ref[2])})
    rec.update(background_stats(small, ring, outer))
    rec.update(shape_size(mask))
    rec.update(colour_stats(wb, mask, 'wb'))
    rec.update(colour_stats(rgb, mask, 'raw'))
    crop, side = crop_square(wb, mask, 512)
    rec['crop_side_px'] = side
    crop_raw, _ = crop_square(rgb, mask, 512)
    tiles, nt = micro_tiles(wb, mask)
    rec['n_tiles'] = nt
    for sub, arr, ext in (('crop512', crop, 'png'), ('crop512_raw', crop_raw, 'png'),
                          ('mask256', cv2.resize(crop[..., 3], (256, 256), interpolation=cv2.INTER_AREA), 'png'),
                          ('tiles', tiles, 'jpg')):
        d = os.path.join(out_dir, sub); os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, f'{key}.{ext}')
        if ext == 'png':
            Image.fromarray(arr).save(fn, optimize=False, compress_level=3)
        else:
            Image.fromarray(arr).save(fn, quality=95)
    return rec
