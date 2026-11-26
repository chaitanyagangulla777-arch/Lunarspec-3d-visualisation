"""Matplotlib figures/HTML for the analysis panel (Qt-free)."""
import html
import numpy as np
from matplotlib.figure import Figure

from .config import CLASS_COLORS, DISPLAY_MAP
from .geometry import format_lonlat
from .spectral_core import smooth_spectrum, normalize_spectrum, find_absorption_minimum

LIB_COLOR = {"USGS": "#d62728", "RELAB": "#1f77b4"}


def build_figure(result, mode="Both", fig=None):
    """mode: 'USGS' | 'RELAB' | 'Both'.  Returns the Figure."""
    fig = fig or Figure(figsize=(6.4, 7.2), dpi=100)
    fig.clear()
    a = result.get("analysis") if result else None
    if not a:
        ax = fig.add_subplot(111); ax.axis("off")
        ax.text(0.5, 0.5, (result or {}).get("message", "Click the Moon (or enter coordinates)\nto extract an M3 spectrum."),
                ha="center", va="center", wrap=True)
        return fig
    libs = [l for l in ("USGS", "RELAB") if l in a["libraries"] and mode in (l, "Both")]
    wl = a["wavelengths"]
    full = normalize_spectrum(smooth_spectrum(a["mean_spectrum"][np.isfinite(a["mean_spectrum"])]))
    n = len(libs) + 1
    gs = fig.add_gridspec(n, 1, height_ratios=[1.0] * len(libs) + [0.8], hspace=0.55)
    for i, lib in enumerate(libs):
        ax = fig.add_subplot(gs[i]); b = a["libraries"][lib]["best"]
        if b is None:
            ax.text(0.5, 0.5, f"{lib}: no valid comparison", ha="center"); ax.axis("off"); continue
        r = b["row"]
        ax.plot(b["wl"], b["lunar"], color="#222", lw=1.8, label="M3 lunar spectrum")
        ax.plot(b["wl"], b["ref"], color=LIB_COLOR[lib], lw=1.5, label=f"{lib}: {r['Mineral Type']}")
        ax.set_title(f"{lib} best match - {r['Mineral Sample'][:48]}\n"
                     f"SAM {r['SAM']:.4f} rad   r {r['Correlation']:.4f}   RMSE {r['RMSE']:.5f}", fontsize=8.5)
        ax.set_xlabel("Wavelength (\u00b5m)", fontsize=8); ax.set_ylabel("Normalised", fontsize=8)
        ax.tick_params(labelsize=8); ax.grid(alpha=.3); ax.legend(fontsize=7.5, loc="best")
        for lo, hi in ((0.8, 1.3), (1.7, 2.4)):          # existing absorption-minimum helper
            f = find_absorption_minimum(b["wl"], b["lunar"], lo, hi) if lo < b["wl"].max() and hi > b["wl"].min() else None
            if f is not None:
                ax.axvline(f[0], color="#888", ls=":", lw=0.8)
    ax = fig.add_subplot(gs[n - 1])
    w = 0.38 if len(libs) > 1 else 0.6
    mins = []
    for lib in libs:
        mins += [m for m in a["libraries"][lib]["ranking"]["Mineral Type"] if m not in mins]
    x = np.arange(len(mins))
    for j, lib in enumerate(libs):
        rk = a["libraries"][lib]["ranking"].set_index("Mineral Type")["Best_SAM"]
        vals = [rk.get(m, np.nan) for m in mins]
        ax.bar(x + (j - (len(libs) - 1) / 2) * w, vals, w, color=LIB_COLOR[lib], label=lib)
    ax.set_xticks(x); ax.set_xticklabels(mins, fontsize=8, rotation=15)
    ax.set_ylabel("Best SAM (rad)", fontsize=8); ax.set_title("Mineral ranking (lower SAM = better match)", fontsize=8.5); ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7.5)
    return fig


def info_html(result, session, lib_choice="Both"):
    if not result:
        return "<i>Click on the Moon or enter coordinates.</i>"
    st = result["status"]
    near = result.get("nearest")
    h = []
    if near:
        h.append(f"<b>Requested:</b> {format_lonlat(near['requested_lat'], near['requested_lon'])}<br>")
    if st == "invalid":
        return f"<span style='color:#c00'><b>{html.escape(result['message'])}</b></span>"
    if st == "no_coverage":
        h.append(f"<span style='color:#c60'><b>{html.escape(result['message'])}</b></span><br>"
                 f"Nearest M3 pixel: {format_lonlat(near['lat'], near['lon'])}<br>"
                 "Region is <b>unclassified</b> (no M3 observation).")
        return "".join(h)
    a = result["analysis"]; obs = near["observation"]
    h.append(f"<b>Nearest M3 pixel:</b> row {near['row']}, column {near['col']} "
             f"(<i>{obs.name}</i>), {near['distance_km']*1000:.0f} m away<br>"
             f"<b>Pixel location:</b> {format_lonlat(near['lat'], near['lon'])}<br>"
             f"<b>Spectrum:</b> mean of {a['region_shape'][0]}\u00d7{a['region_shape'][1]} px window<hr>")
    for lib in ("USGS", "RELAB"):
        if lib not in a["libraries"] or lib_choice not in (lib, "Both"):
            continue
        e = a["libraries"][lib]; rk, df = e["ranking"], e["samples"]
        if df.empty:
            h.append(f"<b>{lib}:</b> no valid comparison.<br>"); continue
        b = df.iloc[0]; cls = session.display_class(e); col = CLASS_COLORS[cls]
        sw = "#%02x%02x%02x" % tuple(int(255 * c) for c in col)
        alts = ", ".join(f"{r['Mineral Type']} (SAM {r['Best_SAM']:.4f})" for _, r in rk.iloc[1:4].iterrows())
        lab = b["Mineral Type"] + ("" if DISPLAY_MAP.get(b["Mineral Type"]) == cls or cls == "Unknown" else "")
        h.append(f"<b>Reference library: {lib}</b><br>"
                 f"Identified mineral: <b>{html.escape(b['Mineral Type'])}</b> "
                 f"<span style='background:{sw};'>&nbsp;&nbsp;</span> map class: {cls}<br>"
                 f"Alternatives: {html.escape(alts) or '-'}<br>"
                 f"SAM: {b['SAM']:.5f} rad ({np.degrees(b['SAM']):.2f}\u00b0) &nbsp; Pearson r: {b['Correlation']:.5f} "
                 f"&nbsp; RMSE: {b['RMSE']:.6f}<br>"
                 f"Best sample: {html.escape(b['Mineral Sample'])}<hr>")
    h.append("<i>Likely mineral signature - not confirmation of a pure mineral.</i>")
    return "".join(h)
