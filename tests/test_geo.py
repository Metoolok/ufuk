import numpy as np
import pytest
from pyproj import Geod

from ufuk.geo import KNOT, to_velocity, to_xy


@pytest.mark.parametrize("lon", [8.0, 11.0, 15.0])
@pytest.mark.parametrize("cog", [0.0, 90.0, 215.0])
def test_velocity_points_where_ship_really_goes(lon, cog):
    lat, sog, seconds = 56.0, 12.0, 60
    lon2, lat2, _ = Geod(ellps="WGS84").fwd(lon, lat, cog, sog * KNOT * seconds)

    start = np.array(to_xy(lat, lon))
    end = np.array(to_xy(lat2, lon2))
    velocity = np.array(to_velocity(lat, lon, sog, cog))

    assert np.allclose((end - start) / seconds, velocity, atol=0.02)
