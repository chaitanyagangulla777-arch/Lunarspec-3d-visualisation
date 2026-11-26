# LunarSpec 3D – interactive M³ mineral exploration

An interactive PyVista/VTK Moon wired directly to the LunarSpec pipeline from
`coordinated_corrected-Copy1.ipynb`. Colours on the globe are the **real per-pixel results** of your
SAM/Pearson/RMSE classification of the M³ RDN data. Nothing is random, simulated or filled in; places
with no M³ pixel stay unclassified (just the Moon texture).

## Install & run

```bash
pip install -r requirements.txt
python run_lunarspec.py --project "C:\Users\CHAITANYA\OneDrive\Desktop\M3_project"
#   (that path is the default, taken from your notebook; also settable via $LUNARSPEC_PROJECT)
```
The project folder must contain what the notebook uses: `M3G..._RDN.HDR/.IMG`, `M3G..._LOC.HDR/.IMG`,
`ASCIIdata_splib07b_cvM3-target.zip`. Any additional `*_RDN.HDR` + `*_LOC.HDR` pair in that folder is
picked up automatically (several observations → several swaths on the Moon).

First start: the Moon texture (NASA SVS CGI Moon Kit, LROC colour map) is downloaded once into
`<project>/.lunarspec_cache` (`--texture-res 2k|4k|8k|16k`, default 4k; or give your own equirectangular image
centred on 0° longitude with `--texture file`). The classified map is cached too, so later starts take seconds.

Other commands
```
python run_lunarspec.py --build-cache            # classify everything, then exit
python run_lunarspec.py --analyze 56 34          # console version of identify_minerals at a lat/lon
python run_lunarspec.py --calibrate              # SAM percentiles + class counts for different rules
python run_lunarspec.py --screenshot m.png --lat 9.6 --lon -20 --alt 400     # headless render
python tests/test_equivalence.py                 # proves viewer == notebook numbers (synthetic data)
```

## Using the viewer
* **Rotate** – drag. **Zoom** – mouse wheel (zooms toward the cursor, altitude-based so it works from
  whole-Moon down to ~2 km). **Joystick-like** – the ▲◀▼▶ pad, arrow buttons, "Joystick" style option.
  Rotation slows automatically as you get closer, so the surface follows the cursor.
* **Click** the surface (trackball mode) → lat/lon, nearest M³ pixel (row/col), identified mineral +
  alternatives, SAM, Pearson r, RMSE, reference library & best sample, and the spectra panel
  (M³ spectrum vs best USGS and best RELAB spectrum, ranking bars, 1 µm/2 µm minima).
* **Crater search** – type a name (Tycho, Copernicus, Aristarchus, …); the view flies there.
* **Coordinates** – enter lat/lon (longitude −180…360, east positive; 0–360 as in LOC files also works) →
  "Go to & analyse". If the nearest valid M³ pixel is farther than `max_snap_km` (3 km) the panel says
  there is no observation and reports the nearest one and its distance.
* **Layers** – texture, graticule (auto-refines 30° → 0.05° as you zoom), craters, M³ coverage outline
  (magenta; cyan fill appears when the overlay is hidden), mineral overlay + opacity, per-mineral visibility,
  reference library for the map (USGS/RELAB) and for the spectra panel (USGS/RELAB/Both).

## How classification maps to colours  (please read)
Per pixel the algorithm is exactly your `identify_minerals()`: 5×5 window mean → clean → Savitzky-Golay →
L2-normalise; every reference resampled to the M³ wavelengths and normalised; SAM / Pearson / RMSE;
mineral = the one with the lowest best-SAM. `lunarspec_viz/spectral_core.py` holds your functions with the
logic unchanged. Only the *speed* differs: references are resampled once and the three metrics are evaluated
for many pixels at once. `tests/test_equivalence.py` checks the result against a literal port of your
function (differences ≈1e-13).

Colour classes are derived from those real results:
| colour | class | rule |
|---|---|---|
| green | Olivine | best match Olivine |
| purple | Orthopyroxene | best match Orthopyroxene |
| orange | Clinopyroxene | best match Clinopyroxene **or Augite** (augite is a Ca-pyroxene; the panel still prints "Augite") |
| yellow | Plagioclase | best match Plagioclase |
| blue | Pyroxene | **my addition**: best match is a pyroxene but best-opx and best-cpx/augite SAM differ by ≤ `pyroxene_margin` (default 0.01 rad) → undifferentiated pyroxene. Set to 0 to disable |
| grey | Unknown | spectrum/coordinates invalid, or (optional) best SAM > threshold |

Your notebook had no "Pyroxene" class and no rejection threshold, so those two rules are new, are
*display rules on top of the unchanged results*, and are adjustable live in "Display rules". The
**defaults are not calibrated to your data** – run `--calibrate` and set them for your scene.
Pixels with a partly invalid spectrum (some NaN bands) are shown as Unknown on the map; the click analysis
still handles them the way the notebook does (clean, then resample to the remaining bands).

## RELAB – important
Your notebook contains **no RELAB data or code**. The viewer therefore runs USGS-only until you supply RELAB
spectra: put RELAB ASCII spectra (two columns, wavelength nm or µm + reflectance, optional point-count first line)
in `<project>/RELAB` (or `--relab DIR`). Mineral type is taken from keywords in file/folder name (same
`MINERAL_KEYWORDS` as the notebook) or from `--relab-catalog catalog.csv` (columns `file,mineral`). Until
then the RELAB panels/options are disabled; nothing is invented. RELAB loading is covered by the same
equivalence test (synthetic RELAB-format files on a different wavelength grid).

## Layout
```
lunarspec_viz/spectral_core.py  your notebook functions (unchanged logic)
lunarspec_viz/config.py         paths, keywords, colours, parameters
lunarspec_viz/m3_data.py        RDN/LOC via spectral memmaps, validity, cKDTree nearest valid pixel
lunarspec_viz/libraries.py      USGS (notebook logic) + RELAB loaders
lunarspec_viz/classifier.py     ReferenceBank (batch SAM/Pearson/RMSE), map classification + cache, pixel analysis
lunarspec_viz/session.py        pipeline facade: analyze(lat, lon) etc.
lunarspec_viz/moon_scene.py     PyVista/VTK scene (globe, graticule, craters, mineral/coverage layers, camera, picking)
lunarspec_viz/spectra_plot.py   Matplotlib figures + info panel HTML
lunarspec_viz/app.py            Qt window (pyvistaqt) ; cli.py / __main__.py entry points
lunarspec_viz/data/craters.csv  crater catalogue (see below)
tests/                          equivalence tests + SYNTHETIC fixtures (tests only, never used by the app)
```
Notes: the notebook's nearest-pixel search used degrees in a flat lat/lon plane; the viewer uses great-circle
distance (cKDTree on unit vectors), which is more accurate at high latitude. Observations spanning lon 0/360 are handled.

## Craters
`data/craters.csv` (`name,lat,lon,diameter_km,source`). Rows marked `web-checked` were cross-checked against
published catalogue values; rows marked `from-memory-verify` should be checked against the IAU/USGS Gazetteer
(planetarynames.wr.usgs.gov). Replace the file or pass `--craters yours.csv` (lon −180..180 or 0..360).
Spot check: the crater rings line up with the craters visible in the texture.

## Limits
* Map resolution: every `--stride`th pixel is classified (default 4) and drawn as one cell; each cell shows the
  result for its centre pixel. `--stride 1` is full resolution (slower to classify once, then cached).
* The globe is a sphere (R = 1737.4 km), no topographic relief.
* M³ L1B *radiance* (RDN) is compared with *reflectance* libraries exactly as in the notebook, so the solar
  continuum is not removed; this is a scientific caveat of the existing method, not changed here.
