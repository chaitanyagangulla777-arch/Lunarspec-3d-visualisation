"""
LunarSpec core spectral functions.

These are the functions from the original LunarSpec notebook
(coordinated_corrected-Copy1.ipynb), moved here WITHOUT any change to their
numerical logic so that the notebook and the 3D viewer share a single
implementation.  In the notebook you can replace the duplicated definitions with:

    from lunarspec_viz.spectral_core import *

Functions: clean_spectrum, smooth_spectrum, normalize_spectrum,
load_one_column_values, load_numeric_spectrum, resample_spectrum,
spectral_angle_mapper, spectral_correlation, spectral_rmse,
find_absorption_minimum.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

__all__ = [
    "clean_spectrum", "smooth_spectrum", "normalize_spectrum",
    "load_one_column_values", "load_numeric_spectrum", "resample_spectrum",
    "spectral_angle_mapper", "spectral_correlation", "spectral_rmse",
    "find_absorption_minimum",
]


def clean_spectrum(wavelengths, spectrum):
    """Removes invalid wavelength and spectrum values."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    valid_mask = np.isfinite(wavelengths) & np.isfinite(spectrum)
    return wavelengths[valid_mask], spectrum[valid_mask]


def smooth_spectrum(spectrum, window_length=7, polyorder=2):
    """Smooths a spectrum using the Savitzky-Golay filter."""
    spectrum = np.asarray(spectrum, dtype=float)
    if len(spectrum) < 3:
        return spectrum
    window_length = min(window_length, len(spectrum))
    if window_length % 2 == 0:
        window_length -= 1
    if window_length <= polyorder:
        return spectrum
    return savgol_filter(spectrum, window_length=window_length, polyorder=polyorder)


def normalize_spectrum(spectrum):
    """Normalizes spectrum using vector normalization."""
    spectrum = np.asarray(spectrum, dtype=float)
    norm_value = np.linalg.norm(spectrum)
    if norm_value == 0:
        return spectrum
    return spectrum / norm_value


def load_one_column_values(file_path):
    """Reads lines containing exactly one numeric value (USGS M3-target format)."""
    values = []
    with open(file_path, "r", errors="ignore") as file:
        for line in file:
            parts = line.strip().replace(",", " ").split()
            numeric_values = []
            for part in parts:
                try:
                    numeric_values.append(float(part))
                except ValueError:
                    pass
            if len(numeric_values) == 1:
                values.append(numeric_values[0])
    return np.asarray(values, dtype=float)


def load_numeric_spectrum(file_path, reference_wavelengths=None):
    """
    Loads a reference spectrum.
    Supported: (1) two columns wavelength, reflectance; (2) one column
    reflectance only (wavelengths supplied by `reference_wavelengths`).
    """
    two_column_rows = []
    with open(file_path, "r", errors="ignore") as file:
        for line in file:
            parts = line.strip().replace(",", " ").split()
            numeric_values = []
            for part in parts:
                try:
                    numeric_values.append(float(part))
                except ValueError:
                    pass
            if len(numeric_values) >= 2:
                two_column_rows.append(numeric_values)

    if len(two_column_rows) >= 2:
        numeric_array = np.asarray(two_column_rows, dtype=float)
        return numeric_array[:, 0], numeric_array[:, 1]

    spectrum = load_one_column_values(file_path)
    if len(spectrum) == 0:
        raise ValueError(f"No numeric spectral data found in:\n{file_path}")
    if reference_wavelengths is None:
        raise ValueError(
            "This file contains one-column spectral data, "
            "but no reference wavelength array was supplied.")
    if len(spectrum) != len(reference_wavelengths):
        raise ValueError(
            f"Spectrum/wavelength length mismatch in:\n{file_path}\n"
            f"Spectrum values: {len(spectrum)}\n"
            f"Reference wavelengths: {len(reference_wavelengths)}")
    return np.asarray(reference_wavelengths, dtype=float), spectrum


def resample_spectrum(source_wavelengths, source_spectrum, target_wavelengths):
    """Interpolates a spectrum onto target wavelengths (overlap range only)."""
    source_wavelengths = np.asarray(source_wavelengths, dtype=float)
    source_spectrum = np.asarray(source_spectrum, dtype=float)
    target_wavelengths = np.asarray(target_wavelengths, dtype=float)

    valid_source = np.isfinite(source_wavelengths) & np.isfinite(source_spectrum)
    source_wavelengths = source_wavelengths[valid_source]
    source_spectrum = source_spectrum[valid_source]

    order = np.argsort(source_wavelengths)
    source_wavelengths = source_wavelengths[order]
    source_spectrum = source_spectrum[order]

    unique_wavelengths, unique_indices = np.unique(source_wavelengths, return_index=True)
    source_wavelengths = unique_wavelengths
    source_spectrum = source_spectrum[unique_indices]

    overlap_min = max(np.min(source_wavelengths), np.min(target_wavelengths))
    overlap_max = min(np.max(source_wavelengths), np.max(target_wavelengths))
    overlap_mask = (target_wavelengths >= overlap_min) & (target_wavelengths <= overlap_max)
    overlap_wavelengths = target_wavelengths[overlap_mask]
    if len(overlap_wavelengths) < 2:
        raise ValueError("No sufficient overlapping wavelength range.")

    interpolation_function = interp1d(
        source_wavelengths, source_spectrum, bounds_error=False, fill_value=np.nan)
    resampled_spectrum = interpolation_function(overlap_wavelengths)
    return overlap_wavelengths, resampled_spectrum, overlap_mask


def spectral_angle_mapper(spectrum_a, spectrum_b):
    """Spectral Angle Mapper (radians). Smaller angle = better match."""
    spectrum_a = np.asarray(spectrum_a, dtype=float)
    spectrum_b = np.asarray(spectrum_b, dtype=float)
    valid_mask = np.isfinite(spectrum_a) & np.isfinite(spectrum_b)
    spectrum_a = spectrum_a[valid_mask]
    spectrum_b = spectrum_b[valid_mask]
    if len(spectrum_a) == 0:
        return np.nan
    dot_product = np.dot(spectrum_a, spectrum_b)
    norm_a = np.linalg.norm(spectrum_a)
    norm_b = np.linalg.norm(spectrum_b)
    if norm_a == 0 or norm_b == 0:
        return np.nan
    cosine_value = np.clip(dot_product / (norm_a * norm_b), -1, 1)
    return np.arccos(cosine_value)


def spectral_correlation(spectrum_a, spectrum_b):
    """Pearson correlation. Closer to +1 = more similar shape."""
    spectrum_a = np.asarray(spectrum_a, dtype=float)
    spectrum_b = np.asarray(spectrum_b, dtype=float)
    valid_mask = np.isfinite(spectrum_a) & np.isfinite(spectrum_b)
    spectrum_a = spectrum_a[valid_mask]
    spectrum_b = spectrum_b[valid_mask]
    if len(spectrum_a) < 2:
        return np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation_matrix = np.corrcoef(spectrum_a, spectrum_b)
    return correlation_matrix[0, 1]


def spectral_rmse(spectrum_a, spectrum_b):
    """Root Mean Square Error. Smaller = better match."""
    spectrum_a = np.asarray(spectrum_a, dtype=float)
    spectrum_b = np.asarray(spectrum_b, dtype=float)
    valid_mask = np.isfinite(spectrum_a) & np.isfinite(spectrum_b)
    spectrum_a = spectrum_a[valid_mask]
    spectrum_b = spectrum_b[valid_mask]
    if len(spectrum_a) == 0:
        return np.nan
    return np.sqrt(np.mean((spectrum_a - spectrum_b) ** 2))


def find_absorption_minimum(wavelengths, spectrum, region_start, region_end):
    """Minimum spectral value inside a wavelength region."""
    region_mask = (wavelengths >= region_start) & (wavelengths <= region_end)
    region_wavelengths = wavelengths[region_mask]
    region_spectrum = spectrum[region_mask]
    if len(region_wavelengths) == 0:
        return None
    minimum_index = np.argmin(region_spectrum)
    return region_wavelengths[minimum_index], region_spectrum[minimum_index]
