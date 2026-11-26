"""Proves the vectorised/cached pipeline == the notebook's identify_minerals() logic."""
import os, sys, tempfile, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")
from make_synthetic import make_project, make_relab
from lunarspec_viz.config import Config
from lunarspec_viz.session import LunarSpecSession
from lunarspec_viz.spectral_core import *
from lunarspec_viz.classifier import classify_observation, analyze_pixel


def notebook_identify(obs, row, col, library, window_size=2):
    """LITERAL port of notebook identify_minerals() steps 5-12 (row/col given)."""
    rows, columns = obs.rows, obs.columns
    r0, r1 = max(0, row - window_size), min(rows, row + window_size + 1)
    c0, c1 = max(0, col - window_size), min(columns, col + window_size + 1)
    region = obs.clean_rdn(obs.rdn[r0:r1, c0:c1, :])
    mean_spectrum = np.nanmean(region, axis=(0, 1))
    valid_wavelengths, valid_spectrum = clean_spectrum(obs.wavelengths, mean_spectrum)
    out = []
    for mineral, samples in library.items():
        for sample in samples:
            try:
                rw = sample["wavelengths"]
                if np.nanmax(rw) > 100: rw = rw / 1000
                ow, aligned, mask = resample_spectrum(rw, sample["spectrum"], valid_wavelengths)
                lun = normalize_spectrum(smooth_spectrum(valid_spectrum[mask]))
                ref = normalize_spectrum(aligned)
                out.append({"Mineral Type": mineral, "Mineral Sample": os.path.basename(sample["file"]),
                            "SAM": spectral_angle_mapper(lun, ref), "Correlation": spectral_correlation(lun, ref),
                            "RMSE": spectral_rmse(lun, ref)})
            except Exception:
                continue
    df = pd.DataFrame(out).dropna().sort_values("SAM").reset_index(drop=True)
    rk = (df.groupby("Mineral Type").agg(Best_SAM=("SAM", "min"), Average_SAM=("SAM", "mean"),
          Best_Correlation=("Correlation", "max"), Average_Correlation=("Correlation", "mean"),
          Best_RMSE=("RMSE", "min")).reset_index().sort_values("Best_SAM").reset_index(drop=True))
    return df, rk


def main():
    tmp = tempfile.mkdtemp()
    make_project(tmp); make_relab(tmp)
    cfg = Config(project_folder=tmp, map_stride=4, cache_dir=os.path.join(tmp, "cache"))
    S = LunarSpecSession(cfg, log=lambda *a, **k: None)
    obs = S.obs_set.observations[0]
    assert obs.rows == 300 and obs.columns == 60 and obs.bands == 256
    print("loaded:", obs.name, obs.rdn.shape, "lat", obs.lat_range, "lon", obs.lon_range)

    # 1) single-pixel: analyze_pixel == notebook logic (incl. edges, no-data, NaN band, window clipping)
    worst = 0
    for (r, c) in [(0, 1), (5, 5), (10, 12), (20, 22), (100, 30), (150, 59), (299, 0), (250, 40), (80, 3)]:
        a = analyze_pixel(obs, r, c, {"USGS": S.bank(obs, "USGS")}, cfg)["libraries"]["USGS"]
        df, rk = notebook_identify(obs, r, c, S.libraries["USGS"])
        mine = a["samples"].drop(columns="_k")
        assert list(mine["Mineral Sample"]) == list(df["Mineral Sample"]) or \
            np.allclose(mine["SAM"].values, df["SAM"].values), (r, c)
        m = mine.merge(df, on=["Mineral Type", "Mineral Sample"], suffixes=("", "_nb"))
        for k in ("SAM", "Correlation", "RMSE"):
            worst = max(worst, np.abs(m[k] - m[k + "_nb"]).max())
        assert list(a["ranking"]["Mineral Type"]) == list(rk["Mineral Type"]), (r, c)
        assert np.allclose(a["ranking"]["Best_SAM"], rk["Best_SAM"], atol=1e-9)
    print(f"single pixel vs notebook logic: max |diff| = {worst:.2e}")
    assert worst < 1e-8

    # 2) map classification (stride 4 and 1) == per-pixel notebook result at sampled centres
    for stride in (4, 1):
        res = classify_observation(obs, S.bank(obs, "USGS"), cfg, stride=stride, use_cache=False)
        rng = np.random.default_rng(0); bad = 0; checked = 0
        for _ in range(25):
            i, j = rng.integers(len(res.rc)), rng.integers(len(res.cc))
            r, c = int(res.rc[i]), int(res.cc[j])
            if not obs.valid_coordinates[r, c]:
                assert not res.ok[i, j]; continue
            sp, _ = obs.window_mean_spectrum(r, c)
            if not np.isfinite(sp).all():
                assert not res.ok[i, j]; continue
            df, rk = notebook_identify(obs, r, c, S.libraries["USGS"])
            d = dict(zip(rk["Mineral Type"], rk["Best_SAM"]))
            got = dict(zip(res.minerals, res.sam_by_mineral[i, j]))
            for m in d: assert abs(d[m] - got[m]) < 1e-5, (stride, r, c, m, d[m], got[m])
            assert res.minerals[int(np.argmin(res.sam_by_mineral[i, j]))] == rk.iloc[0]["Mineral Type"]
            assert abs(res.best_sam[i, j] - df.iloc[0]["SAM"]) < 1e-5
            assert abs(res.best_corr[i, j] - df.iloc[0]["Correlation"]) < 1e-5
            assert abs(res.best_rmse[i, j] - df.iloc[0]["RMSE"]) < 1e-5
            checked += 1
        print(f"map stride {stride}: {checked} sampled pixels identical to notebook logic; "
              f"classified {int(res.ok.sum())}/{res.ok.size} cells")

    # 2b) RELAB bank (different wavelength grid => different overlap masks) == notebook logic
    assert "RELAB" in S.libraries
    rb = S.bank(obs, "RELAB"); print("RELAB samples:", rb.K, "mask groups:", len(rb.groups))
    worst = 0
    for (r, c) in [(5, 5), (100, 30), (200, 10), (280, 50)]:
        a = analyze_pixel(obs, r, c, {"RELAB": rb}, cfg)["libraries"]["RELAB"]
        df, rk = notebook_identify(obs, r, c, S.libraries["RELAB"])
        m = a["samples"].drop(columns="_k").merge(df, on=["Mineral Type", "Mineral Sample"], suffixes=("", "_nb"))
        assert len(m) == len(df)
        for k in ("SAM", "Correlation", "RMSE"):
            worst = max(worst, np.abs(m[k] - m[k + "_nb"]).max())
    print(f"RELAB vs notebook logic: max |diff| = {worst:.2e}"); assert worst < 1e-8
    full = S.analyze(11.2, 0.1)["analysis"]; assert set(full["libraries"]) == {"USGS", "RELAB"}

    # 3) nearest pixel incl. 0/360 wrap, validity, and out-of-coverage handling
    n = S.obs_set.nearest(10.5, 359.9)                 # inside swath
    assert n["distance_km"] < 3, n
    n2 = S.obs_set.nearest(10.5, -0.1)                 # same point, signed longitude
    assert (n["row"], n["col"]) == (n2["row"], n2["col"])
    far = S.analyze(-40, 100); assert far["status"] == "no_coverage"
    assert S.analyze(95, 0)["status"] == "invalid" and S.analyze("x", 0)["status"] == "invalid"
    assert S.analyze(float("nan"), 0)["status"] == "invalid"
    ok = S.analyze(10.5, 359.9); assert ok["status"] == "ok", ok
    nd = S.analyze(float(obs.latitude_map[10, 10]), float(obs.longitude_map[10, 10]))   # no-data pixel
    print("no-data pixel ->", nd["status"], nd.get("message", ""))
    print("wrap + coverage + invalid-input handling OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
