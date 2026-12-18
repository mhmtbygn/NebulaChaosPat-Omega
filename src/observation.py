"""Observation loading, provenance, normalisation and region selection."""
import hashlib, json, pathlib
import numpy as np
import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def normalise(x, lo_pct=0.5, hi_pct=99.5):
    """Percentile clipping to [0, 1] (NaN-safe)."""
    x = np.asarray(x, np.float64); fin = np.isfinite(x)
    lo, hi = np.percentile(x[fin], [lo_pct, hi_pct])
    return np.clip((np.where(fin, x, lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def load_image(path, downsample=8):
    """FITS: first 2D HDU.  Raster: Rec. 709 luma of the 8-bit values (no photometric calibration implied).
    Area-averaged downsampling, then percentile normalisation."""
    path = str(path); meta = {'file': pathlib.Path(path).name, 'sha256': sha256_file(path)}
    if path.lower().endswith(('.fits', '.fit', '.fts', '.fits.gz')):
        from astropy.io import fits
        with fits.open(path) as hdus:
            for h in hdus:
                if h.data is not None and np.squeeze(h.data).ndim == 2:
                    x = np.squeeze(h.data).astype(np.float64)
                    meta['header'] = {k: str(h.header.get(k)) for k in ('TELESCOP', 'INSTRUME', 'OBJECT', 'DATE-OBS', 'FILTER', 'BUNIT', 'SURVEY') if k in h.header}
                    break
        meta['kind'] = 'FITS'
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        arr = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
        x = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        meta['kind'] = 'raster (8-bit colour composite)'
    meta['native_shape'] = list(x.shape)
    if downsample > 1:
        x = cv2.resize(x.astype(np.float32), (x.shape[1] // downsample, x.shape[0] // downsample), interpolation=cv2.INTER_AREA)
    meta['working_shape'] = list(x.shape); meta['downsample'] = downsample
    return normalise(x), meta


def signal_threshold(x, w=32):
    """median + 3 * 1.4826 MAD of the pixels in the darkest 10 % of half-overlapping w x w windows."""
    ys = range(0, x.shape[0] - w + 1, w // 2); zs = range(0, x.shape[1] - w + 1, w // 2)
    means = np.array([[x[y:y + w, z:z + w].mean() for z in zs] for y in ys])
    cut = np.percentile(means, 10)
    pix = np.concatenate([x[y:y + w, z:z + w].ravel() for i, y in enumerate(ys) for j, z in enumerate(zs) if means[i, j] <= cut])
    med = np.median(pix); mad = 1.4826 * np.median(np.abs(pix - med))
    return float(med + 3 * mad)


def load_crab():
    """Working observation of the Crab Nebula (luma, 8x area-averaged, normalised) and its base-scale labels."""
    d = np.load(ROOT / 'data' / 'observation_crab.npz')
    return d['x'].astype(np.float64), d['lab']


def tiles(x, size=128, origin=(64, 64)):
    return [(r, c) for r in range(origin[0], x.shape[0] - size + 1, size) for c in range(origin[1], x.shape[1] - size + 1, size)]


def select_rois(x, tau, n=5, size=128, origin=(64, 64), exclude=((192, 576),)):
    """Non-overlapping test regions: the n tiles with the largest share of pixels above the signal threshold."""
    cand = [(float((x[r:r + size, c:c + size] > tau).mean()), r, c) for r, c in tiles(x, size, origin) if (r, c) not in exclude]
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(r, c) for _, r, c in cand[:n]], cand


def crop(x, rc, size=128):
    return x[rc[0]:rc[0] + size, rc[1]:rc[1] + size]
