"""
OPTIONAL: use the shared core inside your existing notebook instead of its duplicated
function cells.  Paste into a cell:

    from lunarspec_viz.spectral_core import (
        clean_spectrum, smooth_spectrum, normalize_spectrum, load_one_column_values,
        load_numeric_spectrum, resample_spectrum, spectral_angle_mapper,
        spectral_correlation, spectral_rmse, find_absorption_minimum)

Or run the same analysis your identify_minerals() does, through the new pipeline object:

    from lunarspec_viz.config import Config
    from lunarspec_viz.session import LunarSpecSession
    S = LunarSpecSession(Config(project_folder=PROJECT_FOLDER))
    res = S.analyze(latitude=56, longitude=34)       # nearest valid M3 pixel + full ranking
    res["analysis"]["libraries"]["USGS"]["ranking"]   # == your 'Mineral Ranking' table
    res["analysis"]["libraries"]["USGS"]["samples"]   # == your 'Sample Results' table
"""
