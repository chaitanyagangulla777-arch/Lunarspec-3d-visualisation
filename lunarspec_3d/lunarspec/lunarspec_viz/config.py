"""Central configuration.  Defaults reproduce the paths/values of the original notebook.
Override with environment variable LUNARSPEC_PROJECT or CLI flags (see cli.py)."""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Copied unchanged from the notebook ("SEARCH MINERAL FILES" cell)
MINERAL_KEYWORDS: Dict[str, List[str]] = {
    "Olivine": ["olivine"],
    "Orthopyroxene": ["orthopyroxene", "opx", "enstatite", "bronzite", "hypersthene"],
    "Clinopyroxene": ["clinopyroxene", "cpx", "pigeonite", "diopside", "hedenbergite"],
    "Augite": ["augite"],
    "Plagioclase": ["plagioclase", "albite", "anorthite"],
}

# Display classes in the order requested for the legend.
CLASS_ORDER = ["Olivine", "Pyroxene", "Plagioclase", "Clinopyroxene", "Orthopyroxene", "Unknown"]
CLASS_COLORS = {            # RGB 0-1
    "Olivine": (0.18, 0.80, 0.25),        # green
    "Pyroxene": (0.12, 0.40, 1.00),       # blue
    "Plagioclase": (1.00, 0.90, 0.10),    # yellow
    "Clinopyroxene": (1.00, 0.55, 0.00),  # orange
    "Orthopyroxene": (0.60, 0.20, 1.00),  # purple
    "Unknown": (0.55, 0.55, 0.55),        # grey
}
# Pipeline label -> display class.  Augite is a Ca-pyroxene (clinopyroxene).
DISPLAY_MAP = {"Olivine": "Olivine", "Orthopyroxene": "Orthopyroxene",
               "Clinopyroxene": "Clinopyroxene", "Augite": "Clinopyroxene",
               "Plagioclase": "Plagioclase"}
OPX_LABELS = ["Orthopyroxene"]
CPX_LABELS = ["Clinopyroxene", "Augite"]


@dataclass
class Config:
    project_folder: str = os.environ.get(
        "LUNARSPEC_PROJECT", r"C:\Users\CHAITANYA\OneDrive\Desktop\M3_project")
    # Explicit pair (notebook defaults).  Other *_RDN.HDR/*_LOC.HDR pairs in the
    # project folder are discovered automatically when discover_observations=True.
    rdn_name: str = "M3G20090415T202222_V03_RDN.HDR"
    loc_name: str = "M3G20090415T202222_V03_LOC.HDR"
    discover_observations: bool = True

    usgs_zip_name: str = "ASCIIdata_splib07b_cvM3-target.zip"
    usgs_extract_name: str = "USGS_M3_LIBRARY"
    usgs_wavelength_basename: str = "s07_M3t_M3_Wavelengths_TARGET_2011t3_micron_256c.txt"
    relab_folder: Optional[str] = None       # default: <project>/RELAB if it exists
    relab_catalog: Optional[str] = None      # optional CSV: file,mineral

    # LOC band layout, as selected in the notebook
    LONGITUDE_BAND: int = 0
    LATITUDE_BAND: int = 1
    RADIUS_BAND: int = 2

    window_size: int = 2            # notebook default (5x5 mean)
    map_stride: int = 4             # classify every Nth pixel for the 3D map (1 = full res)
    max_snap_km: float = 3.0        # farther than this = "no M3 observation here"
    rdn_nodata_below: float = -900.0  # treat values <= this (e.g. -999) as no-data

    # Display rules applied on top of the unchanged pipeline result (adjustable live in the UI)
    sam_unknown_threshold: Optional[float] = None   # radians; None = no rejection
    pyroxene_margin: float = 0.01                   # radians; 0 disables the "Pyroxene" class

    moon_radius_km: float = 1737.4
    texture_path: Optional[str] = None
    texture_resolution: str = "4k"  # 2k (jpg) | 4k | 8k | 16k (tif) - NASA SVS CGI Moon Kit
    cache_dir: Optional[str] = None
    crater_csv: Optional[str] = None

    def path(self, name):
        return os.path.join(self.project_folder, name)

    @property
    def cache(self):
        d = self.cache_dir or os.path.join(self.project_folder, ".lunarspec_cache")
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def usgs_zip(self): return self.path(self.usgs_zip_name)

    @property
    def usgs_extract(self): return self.path(self.usgs_extract_name)

    @property
    def relab_dir(self):
        if self.relab_folder:
            return self.relab_folder
        p = self.path("RELAB")
        return p if os.path.isdir(p) else None
