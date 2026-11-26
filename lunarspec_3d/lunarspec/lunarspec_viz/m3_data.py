"""M3 RDN/LOC access (same spectral.open_image / memmap approach as the notebook)
and nearest-valid-pixel search (SciPy cKDTree on the unit sphere)."""
import glob
import os
import numpy as np
import spectral
from scipy.spatial import cKDTree

from .geometry import lonlat_to_xyz, chord_to_km, validate_lat_lon, MOON_RADIUS_KM


class M3Observation:
    def __init__(self, rdn_hdr, loc_hdr, cfg):
        self.cfg = cfg
        self.rdn_hdr, self.loc_hdr = rdn_hdr, loc_hdr
        self.name = os.path.basename(rdn_hdr).upper().replace("_RDN.HDR", "")
        self.rdn_image = spectral.open_image(rdn_hdr)
        self.rdn = self.rdn_image.open_memmap(interleave="bip")
        self.loc_image = spectral.open_image(loc_hdr)
        self.loc = self.loc_image.open_memmap(interleave="bip")
        self.rows, self.columns, self.bands = self.rdn.shape
        if self.loc.shape[:2] != self.rdn.shape[:2]:
            raise ValueError(f"{self.name}: RDN {self.rdn.shape[:2]} and LOC "
                             f"{self.loc.shape[:2]} grids differ.")

        wl = self.rdn_image.metadata.get("wavelength")
        if wl is None:
            raise ValueError("Wavelength information was not found in RDN metadata.")
        wavelengths = np.asarray(wl, dtype=float)
        if np.nanmax(wavelengths) > 100:          # nm -> um, as in the notebook
            wavelengths = wavelengths / 1000
        if len(wavelengths) != self.bands:
            raise ValueError("Wavelength count does not match number of bands.")
        self.wavelengths = wavelengths

        self.latitude_map = np.asarray(self.loc[:, :, cfg.LATITUDE_BAND], dtype=float)
        self.longitude_map = np.asarray(self.loc[:, :, cfg.LONGITUDE_BAND], dtype=float)
        lat, lon = self.latitude_map, self.longitude_map
        # Notebook: finite lat/lon.  Added: physical range check to reject LOC fill values.
        self.valid_coordinates = (np.isfinite(lat) & np.isfinite(lon)
                                  & (np.abs(lat) <= 90) & (lon >= -180) & (lon <= 360))
        v = self.valid_coordinates
        self.lat_range = (float(lat[v].min()), float(lat[v].max())) if v.any() else (np.nan, np.nan)
        self.lon_range = (float(lon[v].min()), float(lon[v].max())) if v.any() else (np.nan, np.nan)
        nd = self.rdn_image.metadata.get("data ignore value")
        try:
            self.rdn_nodata = float(nd) if nd is not None else None
        except (TypeError, ValueError):
            self.rdn_nodata = None

    def clean_rdn(self, block):
        """float64 copy with no-data -> NaN."""
        block = np.asarray(block, dtype=float)
        bad = block <= self.cfg.rdn_nodata_below
        if self.rdn_nodata is not None:
            bad |= block == self.rdn_nodata
        if bad.any():
            block = np.where(bad, np.nan, block)
        return block

    def window_mean_spectrum(self, row, col, window_size=None):
        """Notebook logic: nanmean over the clipped (2w+1)^2 window."""
        w = self.cfg.window_size if window_size is None else window_size
        r0, r1 = max(0, row - w), min(self.rows, row + w + 1)
        c0, c1 = max(0, col - w), min(self.columns, col + w + 1)
        region = self.clean_rdn(self.rdn[r0:r1, c0:c1, :])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(region, axis=(0, 1)), region.shape


class ObservationSet:
    """One or more M3 observations + a spatial index of all valid pixels."""

    def __init__(self, observations):
        if not observations:
            raise ValueError("No M3 observations were loaded.")
        self.observations = list(observations)
        pts, oi, rr, cc = [], [], [], []
        for i, o in enumerate(self.observations):
            r, c = np.nonzero(o.valid_coordinates)
            pts.append(lonlat_to_xyz(o.latitude_map[r, c], o.longitude_map[r, c]))
            oi.append(np.full(len(r), i, np.int16)); rr.append(r.astype(np.int32)); cc.append(c.astype(np.int32))
        self._pts = np.concatenate(pts)
        self._oi, self._r, self._c = np.concatenate(oi), np.concatenate(rr), np.concatenate(cc)
        if len(self._pts) == 0:
            raise ValueError("No valid LOC coordinates found in the M3 observation(s).")
        self.tree = cKDTree(self._pts)

    def nearest(self, lat, lon):
        """Nearest valid M3 pixel by great-circle distance.  Always returns the nearest
        pixel; the caller decides whether it is close enough (cfg.max_snap_km)."""
        lat, lon360 = validate_lat_lon(lat, lon)
        d, idx = self.tree.query(lonlat_to_xyz(lat, lon360))
        obs = self.observations[int(self._oi[idx])]
        row, col = int(self._r[idx]), int(self._c[idx])
        return {"observation": obs, "row": row, "col": col,
                "lat": float(obs.latitude_map[row, col]), "lon": float(obs.longitude_map[row, col]) % 360,
                "distance_km": float(chord_to_km(d)), "requested_lat": lat, "requested_lon": lon360}


def _find_ci(folder, name):
    for f in os.listdir(folder):
        if f.lower() == name.lower():
            return os.path.join(folder, f)
    return None


def discover_observations(cfg):
    """Explicit notebook pair first, then any other *_RDN.HDR with a *_LOC.HDR sibling."""
    folder = cfg.project_folder
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Project folder not found: {folder}\n"
                                "Set --project or LUNARSPEC_PROJECT.")
    pairs, seen = [], set()
    r, l = _find_ci(folder, cfg.rdn_name), _find_ci(folder, cfg.loc_name)
    if r and l:
        pairs.append((r, l)); seen.add(r.lower())
    if cfg.discover_observations:
        for f in sorted(os.listdir(folder)):
            if f.upper().endswith("_RDN.HDR"):
                rp = os.path.join(folder, f)
                if rp.lower() in seen:
                    continue
                lp = _find_ci(folder, f[:-len("_RDN.HDR")] + "_LOC.HDR")
                if lp:
                    pairs.append((rp, lp)); seen.add(rp.lower())
    if not pairs:
        raise FileNotFoundError(f"No M3 RDN/LOC header pair found in {folder}")
    return pairs


def load_observations(cfg):
    obs = []
    for rdn, loc in discover_observations(cfg):
        try:
            obs.append(M3Observation(rdn, loc, cfg))
        except Exception as e:                       # keep going; report which failed
            print(f"[warn] could not open {os.path.basename(rdn)}: {e}")
    return ObservationSet(obs)
