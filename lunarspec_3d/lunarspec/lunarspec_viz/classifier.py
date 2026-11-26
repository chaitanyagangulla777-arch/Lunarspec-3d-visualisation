"""
Mineral classification built on the unchanged LunarSpec algorithm.

Per pixel the algorithm is exactly the notebook's identify_minerals():
  window-mean RDN spectrum -> clean -> Savitzky-Golay smooth -> L2-normalise,
  resample each reference onto the M3 wavelengths (overlap only) -> L2-normalise,
  SAM / Pearson / RMSE against every reference sample, rank minerals by best SAM.

ReferenceBank does the resampling ONCE (instead of once per pixel per sample) and
evaluates the three metrics for many pixels with matrix products.  tests/ proves the
numbers equal the notebook function.  Display classes (colours) are derived from the
real per-pixel results by assign_display_class(); nothing is random or synthetic.
"""
import hashlib
import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .config import CLASS_ORDER, DISPLAY_MAP, OPX_LABELS, CPX_LABELS
from .spectral_core import (resample_spectrum, normalize_spectrum, smooth_spectrum,
                            clean_spectrum)

UNKNOWN_ID = CLASS_ORDER.index("Unknown")
HIDDEN_ID = len(CLASS_ORDER)          # cell not drawn (no M3 observation)
CACHE_VERSION = 3


def smooth_spectrum_batch(X, window_length=7, polyorder=2):
    """Row-wise smooth_spectrum() (same window rules)."""
    n = X.shape[1]
    if n < 3:
        return X
    w = min(window_length, n)
    if w % 2 == 0:
        w -= 1
    if w <= polyorder:
        return X
    return savgol_filter(X, window_length=w, polyorder=polyorder, axis=1)


class _Group:
    pass


class ReferenceBank:
    def __init__(self, name, reference_library, wavelengths):
        self.name = name
        self.library = reference_library
        self.wavelengths = np.asarray(wavelengths, float)
        self.samples = []                 # dict per valid sample
        groups = {}
        for mineral, samples in reference_library.items():
            for s in samples:
                try:
                    rw = np.asarray(s["wavelengths"], float)
                    if np.nanmax(rw) > 100:                 # nm -> um (notebook rule)
                        rw = rw / 1000
                    _, aligned, mask = resample_spectrum(rw, s["spectrum"], self.wavelengths)
                    if not np.all(np.isfinite(aligned)):
                        continue                            # notebook: NaN metrics -> dropna
                    rn = normalize_spectrum(aligned)
                    if np.linalg.norm(rn) == 0 or np.std(aligned) == 0:
                        continue
                except Exception:
                    continue
                gi = len(self.samples)
                self.samples.append({"mineral": mineral, "file": s["file"],
                                     "name": os.path.basename(s["file"]),
                                     "mask": mask, "ref_norm": rn})
                g = groups.setdefault(mask.tobytes(), {"mask": mask, "cols": [], "R": []})
                g["cols"].append(gi); g["R"].append(rn)
        self.groups = []
        for g in groups.values():
            o = _Group()
            o.mask, o.cols = g["mask"], np.array(g["cols"])
            o.R = np.vstack(g["R"]); o.nb = o.R.shape[1]
            o.rn = np.linalg.norm(o.R, axis=1)
            o.Rc = o.R - o.R.mean(axis=1, keepdims=True)
            o.rcn = np.linalg.norm(o.Rc, axis=1)
            self.groups.append(o)
        self.minerals = [m for m in reference_library
                         if any(s["mineral"] == m for s in self.samples)]
        self.mineral_cols = [np.array([i for i, s in enumerate(self.samples) if s["mineral"] == m])
                             for m in self.minerals]
        self.K = len(self.samples)

    @property
    def signature(self):
        h = hashlib.md5()
        for s in self.samples:
            h.update(f"{s['mineral']}|{s['name']}|{len(s['ref_norm'])}".encode())
        return h.hexdigest()

    def score(self, X):
        """X: (N, n_bands) raw mean spectra (finite).  Returns SAM, Pearson, RMSE (N,K).
        Invalid combinations get SAM=inf (they would be dropped by dropna in the notebook)."""
        X = np.asarray(X, float)
        N, K = X.shape[0], self.K
        sam = np.full((N, K), np.inf); corr = np.full((N, K), np.nan); rmse = np.full((N, K), np.inf)
        for g in self.groups:
            L = smooth_spectrum_batch(X[:, g.mask])
            nrm = np.linalg.norm(L, axis=1)
            ok = nrm > 0
            Ln = L / np.where(ok, nrm, 1.0)[:, None]
            dot = Ln @ g.R.T
            nln = np.linalg.norm(Ln, axis=1)[:, None]
            s = np.arccos(np.clip(dot / (nln * g.rn[None, :]), -1, 1))
            Lc = Ln - Ln.mean(axis=1, keepdims=True)
            lcn = np.linalg.norm(Lc, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = (Lc @ g.Rc.T) / (lcn[:, None] * g.rcn[None, :])
            r = np.sqrt(np.maximum((nln ** 2 + g.rn[None, :] ** 2 - 2 * dot) / g.nb, 0))
            bad = (~ok | (lcn == 0))
            s[bad] = np.inf; r[bad] = np.inf; c[bad] = np.nan
            s[~np.isfinite(c)] = np.inf
            sam[:, g.cols], corr[:, g.cols], rmse[:, g.cols] = s, c, r
        return sam, corr, rmse

    def reduce(self, sam, corr, rmse):
        """Per pixel: best SAM per mineral (N,M), overall best sample, its metrics."""
        N = sam.shape[0]
        by_min = np.full((N, len(self.minerals)), np.inf)
        for j, cols in enumerate(self.mineral_cols):
            by_min[:, j] = sam[:, cols].min(axis=1)
        best = np.argmin(sam, axis=1)
        ar = np.arange(N)
        bs = sam[ar, best]
        best = np.where(np.isfinite(bs), best, -1)
        return by_min, best, bs, corr[ar, np.maximum(best, 0)], rmse[ar, np.maximum(best, 0)]

    def plot_arrays(self, mean_spectrum, sample_idx):
        """Spectra exactly as compared: lunar (smoothed+normalised) vs reference (normalised)."""
        s = self.samples[sample_idx]
        m = s["mask"]
        lun = normalize_spectrum(smooth_spectrum(np.asarray(mean_spectrum, float)[m]))
        return self.wavelengths[m], lun, s["ref_norm"]


# --------------------------------------------------------------------------- display classes
def assign_display_class(sam_by_mineral, minerals, ok, sam_threshold=None, pyroxene_margin=0.0):
    """Colour class per pixel from REAL pipeline results (best SAM per mineral).
    Pipeline label -> class via DISPLAY_MAP.  Optional rules (both adjustable, both off-able):
      * sam_threshold: best SAM above it -> Unknown
      * pyroxene_margin: best match is a pyroxene but orthopyroxene and clinopyroxene/augite
        best-SAMs differ by <= margin (rad) -> undifferentiated 'Pyroxene'."""
    S = np.asarray(sam_by_mineral, float)
    cls = np.full(ok.shape, UNKNOWN_ID, np.int8)
    if S.shape[-1] == 0:
        return cls
    best = np.argmin(S, axis=-1)
    bs = np.take_along_axis(S, best[..., None], -1)[..., 0]
    good = ok & np.isfinite(bs)
    if sam_threshold is not None:
        good &= bs <= sam_threshold
    disp = np.array([CLASS_ORDER.index(DISPLAY_MAP[m]) if m in DISPLAY_MAP else UNKNOWN_ID
                     for m in minerals], np.int8)
    cls[good] = disp[best[good]]
    opx = [i for i, m in enumerate(minerals) if m in OPX_LABELS]
    cpx = [i for i, m in enumerate(minerals) if m in CPX_LABELS]
    if pyroxene_margin and pyroxene_margin > 0 and opx and cpx:
        so, sc = S[..., opx].min(-1), S[..., cpx].min(-1)
        amb = (good & np.isin(best, opx + cpx) & np.isfinite(so) & np.isfinite(sc)
               & (np.abs(so - sc) <= pyroxene_margin))
        cls[amb] = CLASS_ORDER.index("Pyroxene")
    return cls


# --------------------------------------------------------------------------- map classification
class MapResult:
    FIELDS = ("sam_by_mineral", "best_sample", "best_sam", "best_corr", "best_rmse", "ok")

    def __init__(self, lib, stride, rc, cc, minerals, sample_names, **arrays):
        self.lib, self.stride, self.rc, self.cc = lib, stride, rc, cc
        self.minerals, self.sample_names = minerals, sample_names
        for k in self.FIELDS:
            setattr(self, k, arrays[k])

    def save(self, path):
        np.savez_compressed(path, lib=self.lib, stride=self.stride, rc=self.rc, cc=self.cc,
                            minerals=np.array(self.minerals), sample_names=np.array(self.sample_names),
                            **{k: getattr(self, k) for k in self.FIELDS})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(str(z["lib"]), int(z["stride"]), z["rc"], z["cc"], list(z["minerals"]),
                   list(z["sample_names"]), **{k: z[k] for k in cls.FIELDS})


def _cache_path(cfg, obs, bank, stride):
    h = hashlib.md5()
    st = os.stat(obs.rdn_hdr.replace(".HDR", ".IMG")) if os.path.exists(
        obs.rdn_hdr.replace(".HDR", ".IMG")) else None
    h.update(repr((CACHE_VERSION, obs.name, stride, cfg.window_size, cfg.rdn_nodata_below,
                   bank.signature, st.st_size if st else 0)).encode())
    return os.path.join(cfg.cache, f"{obs.name}_{bank.name}_s{stride}_{h.hexdigest()[:10]}.npz")


def classify_observation(obs, bank, cfg, stride=None, progress=None, use_cache=True):
    stride = max(1, int(stride or cfg.map_stride))
    path = _cache_path(cfg, obs, bank, stride)
    if use_cache and os.path.exists(path):
        return MapResult.load(path)

    w, B, M = cfg.window_size, obs.bands, len(bank.minerals)
    rc = np.arange(stride // 2, obs.rows, stride)
    cc = np.arange(stride // 2, obs.columns, stride)
    nsr, nsc = len(rc), len(cc)
    sbm = np.full((nsr, nsc, M), np.inf, np.float32)
    best_sample = np.full((nsr, nsc), -1, np.int32)
    best_sam = np.full((nsr, nsc), np.inf, np.float32)
    best_corr = np.full((nsr, nsc), np.nan, np.float32)
    best_rmse = np.full((nsr, nsc), np.inf, np.float32)
    ok_all = np.zeros((nsr, nsc), bool)

    per_row_bytes = stride * (obs.columns + 2 * w) * B * 8
    n_chunk = int(max(1, min(nsr, 64e6 // per_row_bytes)))
    centre_valid = obs.valid_coordinates[np.ix_(rc, cc)]
    for i0 in range(0, nsr, n_chunk):
        i1 = min(nsr, i0 + n_chunk)
        top, bot = rc[i0] - w, rc[i1 - 1] + w + 1
        ra, rb = max(0, top), min(obs.rows, bot)
        blk = obs.clean_rdn(obs.rdn[ra:rb])
        blk = np.pad(blk, ((ra - top, bot - rb), (w, w), (0, 0)), constant_values=np.nan)
        n = i1 - i0
        sums = np.zeros((n, nsc, B)); cnt = np.zeros((n, nsc, B))
        for dr in range(2 * w + 1):
            for dc in range(2 * w + 1):
                v = blk[dr: dr + (n - 1) * stride + 1: stride,
                        cc[0] + dc: cc[0] + dc + (nsc - 1) * stride + 1: stride, :]
                f = np.isfinite(v)
                sums += np.where(f, v, 0.0); cnt += f
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt > 0, sums / cnt, np.nan)          # == nanmean of clipped window
        X = mean.reshape(-1, B)
        good = np.isfinite(X).all(axis=1) & centre_valid[i0:i1].reshape(-1)
        idx = np.nonzero(good)[0]
        for s0 in range(0, len(idx), 8000):
            sel = idx[s0:s0 + 8000]
            sam, corr, rmse = bank.score(X[sel])
            bm, bi, bs, bc, br = bank.reduce(sam, corr, rmse)
            rr, cc_ = np.divmod(sel, nsc)
            rr = rr + i0
            sbm[rr, cc_], best_sample[rr, cc_], best_sam[rr, cc_] = bm, bi, bs
            best_corr[rr, cc_], best_rmse[rr, cc_] = bc, br
            ok_all[rr, cc_] = np.isfinite(bs)
        if progress:
            progress(i1 / nsr)
    res = MapResult(bank.name, stride, rc, cc, bank.minerals,
                    [f"{s['mineral']}|{s['name']}" for s in bank.samples],
                    sam_by_mineral=sbm, best_sample=best_sample, best_sam=best_sam,
                    best_corr=best_corr, best_rmse=best_rmse, ok=ok_all)
    if use_cache:
        try:
            res.save(path)
        except OSError as e:
            print(f"[warn] could not write cache: {e}")
    return res


# --------------------------------------------------------------------------- single-pixel analysis
def _tables(bank, sam, corr, rmse):
    rows = []
    for k, s in enumerate(bank.samples):
        if np.isfinite(sam[k]) and np.isfinite(corr[k]) and np.isfinite(rmse[k]):
            rows.append({"Mineral Type": s["mineral"], "Mineral Sample": s["name"],
                         "SAM": sam[k], "Correlation": corr[k], "RMSE": rmse[k], "_k": k})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    df = df.sort_values("SAM").reset_index(drop=True)
    rk = (df.groupby("Mineral Type")
            .agg(Best_SAM=("SAM", "min"), Average_SAM=("SAM", "mean"),
                 Best_Correlation=("Correlation", "max"), Average_Correlation=("Correlation", "mean"),
                 Best_RMSE=("RMSE", "min"))
            .reset_index().sort_values("Best_SAM").reset_index(drop=True))
    return df, rk


def analyze_pixel(obs, row, col, banks, cfg):
    """Run the LunarSpec pipeline at one M3 pixel for each library bank.
    Equivalent to notebook identify_minerals() but for a given (row, col)."""
    mean_spec, region_shape = obs.window_mean_spectrum(row, col)
    out = {"mean_spectrum": mean_spec, "wavelengths": obs.wavelengths, "region_shape": region_shape,
           "row": row, "col": col, "libraries": {}, "error": None}
    if not np.isfinite(mean_spec).any():
        out["error"] = "The selected pixel has no valid radiance data."
        return out
    finite = np.isfinite(mean_spec)
    for name, bank in banks.items():
        use_bank = bank
        if not finite.all():       # notebook cleans NaN bands first, then resamples to what is left
            use_bank = ReferenceBank(name, bank.library, obs.wavelengths[finite])
        spec = mean_spec[finite]
        sam, corr, rmse = use_bank.score(spec[None, :])
        df, rk = _tables(use_bank, sam[0], corr[0], rmse[0])
        entry = {"bank": use_bank, "samples": df, "ranking": rk, "best": None}
        if not df.empty:
            k = int(df.iloc[0]["_k"])
            wl, lun, ref = use_bank.plot_arrays(spec, k)
            entry["best"] = {"row": df.iloc[0], "wl": wl, "lunar": lun, "ref": ref}
        out["libraries"][name] = entry
    return out
