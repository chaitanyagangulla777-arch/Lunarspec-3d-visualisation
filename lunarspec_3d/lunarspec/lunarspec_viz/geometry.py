"""Lunar geometry helpers.  Convention: +Z = north pole, +X = (0 N, 0 E),
longitude increases eastward, M3 LOC files use 0-360 degrees."""
import numpy as np

MOON_RADIUS_KM = 1737.4


def lonlat_to_xyz(lat_deg, lon_deg, radius=1.0):
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    c = np.cos(lat)
    return np.stack([radius * c * np.cos(lon), radius * c * np.sin(lon),
                     radius * np.sin(lat)], axis=-1)


def xyz_to_lonlat(xyz):
    xyz = np.asarray(xyz, dtype=float)
    r = np.linalg.norm(xyz, axis=-1)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2] / r, -1, 1)))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    return lat, lon


def lon_signed(lon_deg):
    """0..360 -> -180..180"""
    return (np.asarray(lon_deg, dtype=float) + 180.0) % 360.0 - 180.0


def format_lonlat(lat, lon360):
    ls = float(lon_signed(lon360))
    return (f"{abs(lat):.4f}\u00b0{'N' if lat >= 0 else 'S'}, "
            f"{abs(ls):.4f}\u00b0{'E' if ls >= 0 else 'W'}  "
            f"(lon 0\u2013360: {float(lon360) % 360:.4f}\u00b0)")


def chord_to_km(chord_unit, radius_km=MOON_RADIUS_KM):
    """Great-circle distance from the chord length between unit vectors."""
    return 2.0 * radius_km * np.arcsin(np.clip(np.asarray(chord_unit) / 2.0, 0, 1))


def great_circle_km(lat1, lon1, lat2, lon2, radius_km=MOON_RADIUS_KM):
    a = lonlat_to_xyz(lat1, lon1)
    b = lonlat_to_xyz(lat2, lon2)
    return float(chord_to_km(np.linalg.norm(a - b, axis=-1), radius_km))


def north_vector(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])


def validate_lat_lon(lat, lon):
    """Return (lat, lon360) or raise ValueError with a user-readable message."""
    try:
        lat = float(lat)
        lon = float(lon)
    except (TypeError, ValueError):
        raise ValueError("Latitude and longitude must be numbers.")
    if not (np.isfinite(lat) and np.isfinite(lon)):
        raise ValueError("Latitude and longitude must be finite numbers.")
    if lat < -90 or lat > 90:
        raise ValueError("Latitude must be between -90 and +90 degrees.")
    if lon < -180 or lon > 360:
        raise ValueError("Longitude must be between -180 and 360 degrees.")
    return lat, lon % 360.0
