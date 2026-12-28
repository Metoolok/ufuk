import numpy as np
from pyproj import Proj, Transformer

MAP = "EPSG:32632"
KNOT = 0.514444

_to_map = Transformer.from_crs("EPSG:4326", MAP, always_xy=True)
_map = Proj(MAP)


def to_xy(lat, lon):
    """Enlem ve boylamı harita üzerindeki metreye çevirir."""
    return _to_map.transform(lon, lat)


def to_velocity(lat, lon, sog, cog):
    """Knot ve dereceyi, haritadaki vx ve vy hızına (m/s) çevirir."""
    tilt = _map.get_factors(lon, lat).meridian_convergence
    angle = np.radians(cog - tilt)
    speed = sog * KNOT
    return speed * np.sin(angle), speed * np.cos(angle)
