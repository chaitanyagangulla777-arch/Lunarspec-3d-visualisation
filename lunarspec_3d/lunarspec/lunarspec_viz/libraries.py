"""Reference libraries.  USGS logic is the notebook's (zip extract, keyword search,
M3-target wavelength file).  RELAB is new: the notebook had no RELAB data, so this
loader reads RELAB ASCII spectra you place in <project>/RELAB and does nothing otherwise."""
import os
import zipfile
import numpy as np

from .config import MINERAL_KEYWORDS
from .spectral_core import load_one_column_values, load_numeric_spectrum


def extract_usgs(cfg):
    if not os.path.exists(cfg.usgs_zip) and not os.path.isdir(cfg.usgs_extract):
        raise FileNotFoundError(f"USGS ZIP file was not found:\n{cfg.usgs_zip}")
    if not os.path.exists(cfg.usgs_extract):
        os.makedirs(cfg.usgs_extract, exist_ok=True)
        with zipfile.ZipFile(cfg.usgs_zip, "r") as z:
            z.extractall(cfg.usgs_extract)
    files = []
    for root, _, fs in os.walk(cfg.usgs_extract):
        files += [os.path.join(root, f) for f in fs]
    return files


def match_mineral_files(files, keywords=MINERAL_KEYWORDS, include_parent_dir=False):
    out = {m: [] for m in keywords}
    for fp in files:
        low = os.path.basename(fp).lower()
        if include_parent_dir:
            low += " " + os.path.basename(os.path.dirname(fp)).lower()
        for m, kws in keywords.items():
            if any(k in low for k in kws):
                out[m].append(fp)
    return out


def build_reference_library(mineral_files, reference_wavelengths=None, verbose=False):
    """Returns the notebook's structure: {mineral: [{file, wavelengths, spectrum}, ...]}"""
    lib = {}
    for mineral, files in mineral_files.items():
        lib[mineral] = []
        for fp in files:
            try:
                w, s = load_numeric_spectrum(fp, reference_wavelengths=reference_wavelengths)
                lib[mineral].append({"file": fp, "wavelengths": np.asarray(w, float),
                                     "spectrum": np.asarray(s, float)})
            except Exception as e:
                if verbose:
                    print(f"[skip] {os.path.basename(fp)}: {e}")
    return lib


def load_usgs_library(cfg):
    files = extract_usgs(cfg)
    wl_file = next((f for f in files if os.path.basename(f) == cfg.usgs_wavelength_basename), None)
    if wl_file is None:
        raise FileNotFoundError(f"Could not find USGS M3 wavelength file: {cfg.usgs_wavelength_basename}")
    ref_wl = load_one_column_values(wl_file)
    lib = build_reference_library(match_mineral_files(files), ref_wl)
    if sum(len(v) for v in lib.values()) == 0:
        raise RuntimeError("No USGS mineral spectra could be loaded.")
    return lib


def load_relab_library(cfg):
    """Returns a library dict, or None if no RELAB data is configured."""
    d = cfg.relab_dir
    if not d or not os.path.isdir(d):
        return None
    files = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f.lower().endswith((".txt", ".asc", ".tab", ".csv", ".dat", ".spc")) \
                    and not f.lower().startswith("relab_catalog"):
                files.append(os.path.join(root, f))
    if cfg.relab_catalog and os.path.exists(cfg.relab_catalog):
        import pandas as pd
        cat = pd.read_csv(cfg.relab_catalog)
        fcol = next(c for c in cat.columns if c.lower() in ("file", "filename"))
        mcol = next(c for c in cat.columns if c.lower() in ("mineral", "mineral_type"))
        by_name = {os.path.basename(f).lower(): f for f in files}
        mf = {m: [] for m in MINERAL_KEYWORDS}
        for _, r in cat.iterrows():
            f = by_name.get(os.path.basename(str(r[fcol])).lower())
            m = str(r[mcol]).strip().title()
            if f and m in mf:
                mf[m].append(f)
    else:
        mf = match_mineral_files(files, include_parent_dir=True)
    lib = build_reference_library(mf, None)       # RELAB files are two-column
    n = sum(len(v) for v in lib.values())
    return lib if n else None
