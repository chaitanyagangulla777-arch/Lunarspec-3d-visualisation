"""Command line entry points.

  python -m lunarspec_viz                      launch the interactive viewer
  python -m lunarspec_viz --project D:\\M3      ... with a different project folder
  python -m lunarspec_viz --build-cache         classify all observations and exit
  python -m lunarspec_viz --analyze 56 34       run the pipeline at a coordinate (console)
  python -m lunarspec_viz --screenshot a.png --lat 9.6 --lon -20 --alt 400   (headless render)
  python -m lunarspec_viz --calibrate           print SAM statistics to choose display thresholds
"""
import argparse
import sys
import numpy as np

from .config import Config


def parse(argv=None):
    p = argparse.ArgumentParser(prog="lunarspec_viz", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", help="folder with M3 RDN/LOC, USGS zip (default: notebook path / $LUNARSPEC_PROJECT)")
    p.add_argument("--relab", help="folder with RELAB ASCII spectra (default: <project>/RELAB)")
    p.add_argument("--relab-catalog", help="CSV with columns file,mineral for RELAB spectra")
    p.add_argument("--texture", help="local equirectangular Moon image (0 deg lon centred); default NASA SVS download")
    p.add_argument("--texture-res", default="4k", choices=["2k", "4k", "8k", "16k"])
    p.add_argument("--craters", help="CSV: name,lat,lon,diameter_km")
    p.add_argument("--stride", type=int, help="classify every Nth pixel for the map (1 = full resolution)")
    p.add_argument("--window", type=int, help="window half-size, pixels (notebook default 2 = 5x5)")
    p.add_argument("--sam-threshold", type=float, help="best SAM above this (rad) -> Unknown")
    p.add_argument("--pyroxene-margin", type=float, help="opx/cpx SAM difference (rad) treated as undifferentiated Pyroxene; 0 = off")
    p.add_argument("--max-snap-km", type=float)
    p.add_argument("--cache-dir")
    p.add_argument("--build-cache", action="store_true")
    p.add_argument("--analyze", nargs=2, type=float, metavar=("LAT", "LON"))
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--screenshot", metavar="PNG")
    p.add_argument("--lat", type=float, default=0.0); p.add_argument("--lon", type=float, default=0.0)
    p.add_argument("--alt", type=float, default=5500.0, help="camera altitude in km")
    p.add_argument("--size", default="1400x900")
    p.add_argument("--no-overlay", action="store_true", help="screenshot without M3 data (texture/craters only)")
    return p.parse_args(argv)


def make_config(a):
    c = Config()
    for src, dst in (("project", "project_folder"), ("relab", "relab_folder"), ("relab_catalog", "relab_catalog"),
                     ("texture", "texture_path"), ("texture_res", "texture_resolution"), ("craters", "crater_csv"),
                     ("stride", "map_stride"), ("window", "window_size"), ("sam_threshold", "sam_unknown_threshold"),
                     ("max_snap_km", "max_snap_km"), ("cache_dir", "cache_dir")):
        v = getattr(a, src)
        if v is not None:
            setattr(c, dst, v)
    if a.pyroxene_margin is not None:
        c.pyroxene_margin = a.pyroxene_margin
    return c


def main(argv=None):
    a = parse(argv)
    cfg = make_config(a)
    if a.screenshot:
        return screenshot(a, cfg)
    if a.build_cache or a.analyze or a.calibrate:
        from .session import LunarSpecSession
        S = LunarSpecSession(cfg)
        if a.build_cache or a.calibrate:
            for lib in S.library_names:
                maps = S.classify_all(lib, progress=lambda f: print(f"\r  {f*100:5.1f}%", end=""))
                print()
                for name, r in maps.items():
                    v = r.best_sam[r.ok]
                    print(f"[{lib}] {name}: {int(r.ok.sum())}/{r.ok.size} cells classified")
                    if a.calibrate and v.size:
                        q = np.percentile(v, [1, 10, 25, 50, 75, 90, 99])
                        print("  best-SAM percentiles (rad) 1/10/25/50/75/90/99:", np.round(q, 4))
                        from .classifier import assign_display_class
                        from .config import CLASS_ORDER
                        for marg in (0.0, 0.005, 0.01, 0.02):
                            c = assign_display_class(r.sam_by_mineral, r.minerals, r.ok, cfg.sam_unknown_threshold, marg)
                            cnt = {n: int((c == i).sum()) for i, n in enumerate(CLASS_ORDER)}
                            print(f"  pyroxene_margin={marg}: {cnt}")
        if a.analyze:
            res = S.analyze(*a.analyze)
            from .spectra_plot import info_html
            import re
            print(re.sub(r"<[^>]+>", "", info_html(res, S).replace("<br>", "\n").replace("<hr>", "\n---\n")))
        return 0
    from .app import run_app
    return run_app(cfg)


def screenshot(a, cfg):
    import pyvista as pv
    from .viewer import create_scene
    session = None
    if not a.no_overlay:
        from .session import LunarSpecSession
        session = LunarSpecSession(cfg)
    w, h = (int(x) for x in a.size.lower().split("x"))
    pl = pv.Plotter(off_screen=True, window_size=(w, h))
    scene = create_scene(pl, cfg, session)
    scene.fly_to(a.lat, a.lon, a.alt, steps=1)
    scene.update_view_dependent(force=True)
    pl.screenshot(a.screenshot)
    print("saved", a.screenshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
