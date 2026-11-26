"""Moon surface texture.  Priority: cfg.texture_path -> cached NASA SVS CGI Moon Kit
(LROC colour map, plate carree, centred on 0 deg longitude) -> download -> None."""
import os
import urllib.request
import numpy as np

BASE = "https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/"
FILES = {"2k": "lroc_color_2k.jpg", "4k": "lroc_color_16bit_srgb_4k.tif",
         "8k": "lroc_color_16bit_srgb_8k.tif", "16k": "lroc_color_16bit_srgb_16k.tif"}


def _download(url, dest, log):
    log(f"Downloading {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); got += len(b)
            if total:
                log(f"  {got / 1e6:.0f}/{total / 1e6:.0f} MB", end="\r")
    os.replace(tmp, dest)


def _to_rgb8(path):
    """Read jpg/png/tif (incl. 16-bit) -> uint8 (H, W, 3), top row first."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        a = a[..., :3]
        if a.dtype == np.uint16:
            a = (a / 257.0).astype(np.uint8)
        elif a.dtype != np.uint8:
            a = np.clip(a * 255, 0, 255).astype(np.uint8)
        return a
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path).convert("RGB"))


def load_texture_array(cfg, log=print):
    """Returns uint8 RGB array or None (then the viewer shows a plain grey Moon)."""
    p = cfg.texture_path
    if p and os.path.exists(p):
        return _to_rgb8(p)
    name = FILES.get(cfg.texture_resolution, FILES["4k"])
    dest = os.path.join(cfg.cache, name)
    try:
        if not os.path.exists(dest):
            _download(BASE + name, dest, log)
        return _to_rgb8(dest)
    except Exception as e:
        log(f"[warn] Moon texture unavailable ({type(e).__name__}: {e}). "
            "Set --texture to a local equirectangular Moon image (0\u00b0 longitude centred). "
            "Showing an untextured Moon.")
        return None
