"""SYNTHETIC test fixtures (ENVI RDN/LOC + fake USGS-format zip).
FOR AUTOMATED TESTS ONLY - never used by the application, never a scientific result."""
import os, zipfile
import numpy as np

WL_UM = 0.46 + 0.01 * np.arange(256)          # 256 channels like the USGS M3-target grid
ROWS, COLS = 300, 60


def _g(c, w, d):
    return d * np.exp(-0.5 * ((WL_UM - c) / w) ** 2)


def ref_spectrum(kind, v=0.0):
    base = 0.6 + 0.12 * (WL_UM - 0.46) - 0.0
    if kind == "olivine":   s = base - _g(1.05 + v, 0.11, 0.35)
    elif kind == "opx":     s = base - _g(0.92 + v, 0.07, 0.3) - _g(1.9 + v, 0.18, 0.25)
    elif kind == "cpx":     s = base - _g(1.0 + v, 0.08, 0.3) - _g(2.15 + v, 0.2, 0.28)
    elif kind == "augite":  s = base - _g(1.03 + v, 0.09, 0.28) - _g(2.2 + v, 0.2, 0.3)
    else:                   s = base - _g(1.25 + v, 0.1, 0.1)
    return s


def write_envi(path_noext, arr_bil, header_extra):
    arr_bil.astype("<f4" if header_extra["dt"] == 4 else "<f8").tofile(path_noext + ".IMG")
    lines, samples, bands = arr_bil.shape[0], arr_bil.shape[2] if False else None, None


def make_project(folder):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(1)
    kinds = ["olivine", "opx", "cpx", "plag"]
    rdn = np.zeros((ROWS, COLS, 256), np.float32)
    for r in range(ROWS):
        k = kinds[min(3, r // 75)]
        for c in range(COLS):
            sp = ref_spectrum(k, 0.01 * rng.standard_normal()) * (30 + 5 * rng.random())
            rdn[r, c] = sp * (1 + 0.01 * rng.standard_normal(256))
    rdn[10, 10, :] = -999.0                       # no-data pixel
    rdn[20, 20, 5] = np.nan                       # single bad band
    lat = 10 + 0.01 * np.arange(ROWS)[:, None] + 0 * np.arange(COLS)[None, :]
    lon = (359.4 + 0.02 * np.arange(COLS)[None, :] + 0.0005 * np.arange(ROWS)[:, None]) % 360
    rad = np.full_like(lat, 1737400.0)
    loc = np.stack([lon, lat, rad], axis=-1)      # bands: lon, lat, radius (as in the notebook)
    loc[0, 0] = -999.0                            # invalid LOC pixel (fill)
    loc[50, 30, 0] = np.nan
    name = "M3GTEST_V03"
    # BIL on disk, like real M3 files
    rdn.transpose(0, 2, 1).astype("<f4").tofile(os.path.join(folder, name + "_RDN.IMG"))
    loc.transpose(0, 2, 1).astype("<f8").tofile(os.path.join(folder, name + "_LOC.IMG"))
    wl_nm = ", ".join(f"{w*1000:.3f}" for w in WL_UM)
    hdr = lambda lines, samples, bands, dt: (
        "ENVI\nsamples = %d\nlines = %d\nbands = %d\nheader offset = 0\nfile type = ENVI Standard\n"
        "data type = %d\ninterleave = bil\nbyte order = 0\n" % (samples, lines, bands, dt))
    open(os.path.join(folder, name + "_RDN.HDR"), "w").write(
        hdr(ROWS, COLS, 256, 4) + "wavelength units = Nanometers\nwavelength = {%s}\n" % wl_nm)
    open(os.path.join(folder, name + "_LOC.HDR"), "w").write(
        hdr(ROWS, COLS, 3, 5) + "band names = {Longitude, Latitude, Radius}\n")

    lib = os.path.join(folder, "lib_src"); os.makedirs(lib, exist_ok=True)
    def wf(fn, spec):
        open(os.path.join(lib, fn), "w").write("splib synthetic test spectrum\n" +
                                               "\n".join(f"{x:.6f}" for x in spec) + "\n")
    wf("s07_M3t_M3_Wavelengths_TARGET_2011t3_micron_256c.txt", WL_UM)
    for i, v in enumerate([-0.02, 0.0, 0.03]):
        wf(f"splib_Olivine_sample{'abc'[i]}.txt", ref_spectrum("olivine", v))
        wf(f"splib_Orthopyroxene_enstatite_{'abc'[i]}.txt", ref_spectrum("opx", v))
        wf(f"splib_Clinopyroxene_diopside_{'abc'[i]}.txt", ref_spectrum("cpx", v))
        wf(f"splib_Augite_{'abc'[i]}.txt", ref_spectrum("augite", v))
        wf(f"splib_Plagioclase_albite_{'abc'[i]}.txt", ref_spectrum("plag", v))
    with zipfile.ZipFile(os.path.join(folder, "ASCIIdata_splib07b_cvM3-target.zip"), "w") as z:
        for f in os.listdir(lib):
            z.write(os.path.join(lib, f), f)
    return folder


def make_relab(folder):
    """RELAB-style ASCII: first line = point count, then 'wavelength_nm reflectance' pairs on a
    DIFFERENT grid (400-2500 nm, 5 nm) -> exercises resampling and multi-mask groups."""
    d = os.path.join(folder, "RELAB"); os.makedirs(d, exist_ok=True)
    wl_nm = np.arange(400, 2501, 5.0)
    def wf(fn, kind, v):
        spec = np.interp(wl_nm / 1000, WL_UM, ref_spectrum(kind, v))
        with open(os.path.join(d, fn), "w") as f:
            f.write(f"{len(wl_nm)}\n")
            for w, r in zip(wl_nm, spec): f.write(f"{w:.1f} {r:.6f}\n")
    for i, v in enumerate([-0.015, 0.012]):
        wf(f"relab_olivine_{i}.asc", "olivine", v)
        wf(f"relab_orthopyroxene_{i}.asc", "opx", v)
        wf(f"relab_clinopyroxene_{i}.asc", "cpx", v)
        wf(f"relab_plagioclase_{i}.asc", "plag", v)
    return d
