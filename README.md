LunarSpec 3D
Interactive 3D Moon explorer for mineral identification from NASA Chandrayaan-1 M³ hyperspectral data. It extends the LunarSpec spectral-matching pipeline with a PyVista/VTK globe where every colour is a real classification result, never simulated data.
What it does
Rotatable, zoomable textured Moon with a lat/lon graticule that refines as you zoom
Crater catalogue with search and fly-to; direct latitude/longitude navigation
M³ swath draped on the globe, coloured by mineral class; unobserved areas stay unclassified
Click any point to get the nearest M³ pixel, identified mineral, alternatives, SAM, Pearson r, RMSE, the reference library used, and a spectral comparison plot
Layer controls: mineral filters, overlay opacity, coverage outline, craters, texture, USGS/RELAB selection
How it works
1. Spectral pipeline (unchanged from the original notebook). For each pixel: 5×5 window mean of RDN radiance → Savitzky-Golay smoothing → L2 normalisation. Each reference spectrum is resampled onto the M³ wavelengths (overlap range only) and normalised. Similarity is computed with Spectral Angle Mapper (SAM), Pearson correlation and RMSE. A mineral's score is its best SAM across all its reference samples, and the lowest score wins.

2. Batch classification for speed. The notebook scores one pixel at a time. ReferenceBank resamples all references once, then computes SAM, Pearson and RMSE for thousands of pixels at once with matrix products. A test compares this against a literal port of the notebook's identify_minerals(); results agree to about 1e-13.

3. Map generation and caching. Every Nth pixel (default 4) is classified in row chunks and drawn as one cell using that pixel's result. Results are cached to disk, so later launches skip classification. Per-pixel best-SAM for each mineral is stored, so display rules can be changed live without reclassifying.

4. Colour classes.

Colour
Class
Source
Green
Olivine
best match
Purple
Orthopyroxene
best match
Orange
Clinopyroxene
best match (Augite is mapped here)
Yellow
Plagioclase
best match
Blue
Pyroxene
optional rule: orthopyroxene and clinopyroxene SAM within a margin
Grey
Unknown
invalid spectrum, or optional SAM threshold exceeded


The Pyroxene class and the SAM threshold are display rules added on top of the pipeline results and are adjustable in the UI.

5. Geometry and spatial search. M³ LOC files give per-pixel lat/lon, which is converted to 3D unit vectors on the sphere. A SciPy cKDTree finds the nearest valid pixel by great-circle distance. Longitude wrap (0°/360°), fill values and out-of-range coordinates are handled; if the nearest pixel is farther than a snap limit, the location is reported as having no M³ coverage.

6. 3D rendering. The globe is a custom lat/lon sphere mesh with explicit texture coordinates (NASA LROC colour map). The M³ swath is a quad mesh built from LOC geometry, with colours set through a VTK lookup table, so class visibility and opacity change without rebuilding geometry. Camera zoom is altitude-based with min/max limits, and rotation slows near the surface. Click picking is an analytic ray–sphere intersection.

7. Reference libraries. USGS splib07b (M³-target) is loaded as in the notebook. A RELAB loader is included for user-supplied RELAB ASCII spectra; with no RELAB data, RELAB features are disabled rather than faked.
Tech stack
Python · PyVista · VTK · pyvistaqt + PySide6/PyQt (via qtpy) · NumPy · Pandas · SciPy (signal, interpolate, spatial) · Matplotlib · spectral (ENVI files) · tifffile/Pillow
Project structure
lunarspec_viz/
  spectral_core.py   notebook functions (SAM, Pearson, RMSE, smoothing, resampling)
  config.py          parameters, keywords, colours
  m3_data.py         RDN/LOC access, validity masks, nearest-pixel KD-tree
  libraries.py       USGS and RELAB loaders
  classifier.py      batch scoring, map classification, caching, pixel analysis
  session.py         pipeline facade (lat/lon → analysis)
  moon_scene.py      PyVista/VTK scene, layers, camera, picking
  spectra_plot.py    Matplotlib figures and info panel
  app.py             Qt window and controls
tests/               equivalence tests with synthetic fixtures
Scientific notes and limitations
M³ radiance is compared against reflectance libraries as in the original method; the solar continuum is not removed.
Results indicate likely mineral signatures, not confirmed pure minerals.
The Pyroxene margin and Unknown threshold defaults are not calibrated to any dataset and should be tuned.
The globe is a sphere with no topographic relief.
Some crater coordinates are marked for verification against the IAU/USGS Gazetteer.
Tests use synthetic data only; the app itself never generates data.
