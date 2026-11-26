"""Crater catalogue + search.  Any CSV with columns name,lat,lon,diameter_km can be used
(lon east-positive, -180..180 or 0..360), e.g. an export of the IAU/USGS Gazetteer."""
import os
import unicodedata
import pandas as pd

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "craters.csv")


def _fold(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


class CraterCatalog:
    def __init__(self, path=None):
        df = pd.read_csv(path or DEFAULT_CSV)
        df.columns = [c.strip().lower() for c in df.columns]
        need = {"name", "lat", "lon", "diameter_km"}
        if not need.issubset(df.columns):
            raise ValueError(f"Crater CSV needs columns {sorted(need)}")
        df = df.dropna(subset=["name", "lat", "lon", "diameter_km"]).copy()
        df = df[(df.lat.abs() <= 90) & (df.diameter_km > 0)]
        df["lon360"] = df["lon"] % 360.0
        df["key"] = df["name"].map(_fold)
        self.df = df.sort_values("diameter_km", ascending=False).reset_index(drop=True)

    @property
    def names(self):
        return sorted(self.df["name"].tolist())

    def search(self, text, limit=10):
        q = _fold(text)
        if not q:
            return self.df.iloc[0:0]
        k = self.df["key"]
        exact = self.df[k == q]
        starts = self.df[k.str.startswith(q) & (k != q)]
        contains = self.df[k.str.contains(q, regex=False) & ~k.str.startswith(q)]
        return pd.concat([exact, starts, contains]).head(limit)

    @staticmethod
    def view_altitude_km(diameter_km):
        """Camera altitude that frames a crater of this diameter with context around it."""
        return max(6.0 * diameter_km, 40.0)
