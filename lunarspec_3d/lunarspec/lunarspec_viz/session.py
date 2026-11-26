"""LunarSpecSession = the notebook pipeline as a reusable object (observations,
reference libraries, banks, per-pixel analysis, cached map classification)."""
import numpy as np

from .config import Config, CLASS_ORDER
from .m3_data import load_observations
from .libraries import load_usgs_library, load_relab_library
from .classifier import ReferenceBank, classify_observation, analyze_pixel, assign_display_class
from .geometry import validate_lat_lon


class LunarSpecSession:
    def __init__(self, cfg: Config, log=print):
        self.cfg, self.log = cfg, log
        log("Opening M3 observations ...")
        self.obs_set = load_observations(cfg)
        for o in self.obs_set.observations:
            log(f"  {o.name}: {o.rows} x {o.columns} px, {o.bands} bands, lat {o.lat_range[0]:.2f}..{o.lat_range[1]:.2f}, "
                f"lon {o.lon_range[0]:.2f}..{o.lon_range[1]:.2f}")
        log("Loading USGS library ...")
        self.libraries = {"USGS": load_usgs_library(cfg)}
        log("  " + ", ".join(f"{m}: {len(v)}" for m, v in self.libraries["USGS"].items()))
        rel = load_relab_library(cfg)
        if rel:
            self.libraries["RELAB"] = rel
            log("RELAB library: " + ", ".join(f"{m}: {len(v)}" for m, v in rel.items()))
        else:
            log("RELAB library: not found (place RELAB ASCII spectra in <project>/RELAB or pass --relab). "
                "RELAB comparison is disabled.")
        self._banks = {}

    @property
    def library_names(self):
        return list(self.libraries)

    def bank(self, obs, lib):
        key = (obs.name, lib)
        if key not in self._banks:
            self._banks[key] = ReferenceBank(lib, self.libraries[lib], obs.wavelengths)
        return self._banks[key]

    def classify_all(self, lib, progress=None):
        out = {}
        for o in self.obs_set.observations:
            self.log(f"Classifying {o.name} against {lib} (stride {self.cfg.map_stride}) ...")
            out[o.name] = classify_observation(o, self.bank(o, lib), self.cfg, progress=progress)
        return out

    def analyze(self, lat, lon):
        """Coordinate -> nearest valid M3 pixel -> full pipeline result.  Never raises for
        user errors; returns {'status': ...}."""
        try:
            lat, lon = validate_lat_lon(lat, lon)
        except ValueError as e:
            return {"status": "invalid", "message": str(e)}
        near = self.obs_set.nearest(lat, lon)
        res = {"status": "ok", "nearest": near}
        if near["distance_km"] > self.cfg.max_snap_km:
            res["status"] = "no_coverage"
            res["message"] = (f"No M3 observation at this location. Nearest valid M3 pixel is "
                              f"{near['distance_km']:.1f} km away.")
            return res
        obs = near["observation"]
        banks = {lib: self.bank(obs, lib) for lib in self.libraries}
        a = analyze_pixel(obs, near["row"], near["col"], banks, self.cfg)
        if a["error"]:
            res["status"], res["message"] = "invalid", a["error"]
            return res
        res["analysis"] = a
        return res

    def display_class(self, analysis_lib):
        """Colour class the map rules give this pixel (from the same real result)."""
        bank, rk = analysis_lib["bank"], analysis_lib["ranking"]
        if rk.empty:
            return "Unknown"
        d = dict(zip(rk["Mineral Type"], rk["Best_SAM"]))
        sam = np.array([[d.get(m, np.inf) for m in bank.minerals]])
        c = assign_display_class(sam, bank.minerals, np.array([True]),
                                 self.cfg.sam_unknown_threshold, self.cfg.pyroxene_margin)
        return CLASS_ORDER[int(c[0])]
