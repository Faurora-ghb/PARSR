"""Physical-distance topographic feature representation (Eq. 3)."""
import numpy as np

EARTH_RADIUS_KM = 6371.0


def _broadcast_grid(coord, shape, axis, name):
    arr = np.asarray(coord, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != shape[axis]:
            raise ValueError(f'{name} length {arr.shape[0]} does not match grid axis {axis} ({shape[axis]})')
        arr = np.broadcast_to(arr[:, None] if axis == 0 else arr[None, :], shape)
    elif arr.shape != shape:
        raise ValueError(f'{name} shape {arr.shape} does not match elevation shape {shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} must be finite')
    return arr


def terrain_gradient_magnitude(elevation, *, dy_km=None, dx_km=None,
                               lat=None, lon=None, y_km=None, x_km=None):
    """Compute terrain gradient magnitude S = sqrt((dE/dx)^2 + (dE/dy)^2) in m/km.

    Horizontal distances are computed in metric units (km) from one of:
      1. Geographic coordinates (`lat`, `lon` in degrees, 1-D or 2-D) via spherical
         Earth geometry (accounting for latitude-dependent meridian convergence).
      2. Projected metric coordinates (`y_km`, `x_km` in km, 1-D or 2-D).
      3. Uniform metric grid spacings (`dy_km`, `dx_km` in km; defaults to 1.0 km).
    """
    elev = np.asarray(elevation, dtype=np.float64)
    if elev.ndim != 2 or not np.isfinite(elev).all() or min(elev.shape) < 2:
        raise ValueError('elevation must be a finite aligned 2-D field')

    if (lat is None) != (lon is None):
        raise ValueError('lat and lon must both be provided')
    if (y_km is None) != (x_km is None):
        raise ValueError('y_km and x_km must both be provided')

    if lat is not None and lon is not None:
        lat_rad = np.deg2rad(_broadcast_grid(lat, elev.shape, 0, 'lat'))
        lon_rad = np.deg2rad(_broadcast_grid(lon, elev.shape, 1, 'lon'))
        cos_lat = np.cos(lat_rad)
        dlat_y = np.gradient(lat_rad, axis=0)
        dlon_y = np.gradient(lon_rad, axis=0)
        dlat_x = np.gradient(lat_rad, axis=1)
        dlon_x = np.gradient(lon_rad, axis=1)
        ds_y_km = EARTH_RADIUS_KM * np.hypot(dlat_y, cos_lat * dlon_y)
        ds_x_km = EARTH_RADIUS_KM * np.hypot(dlat_x, cos_lat * dlon_x)
        if np.any(ds_y_km <= 0) or np.any(ds_x_km <= 0):
            raise ValueError('geographic grid spacing must be strictly positive')
        dE_dy = np.gradient(elev, axis=0) / ds_y_km
        dE_dx = np.gradient(elev, axis=1) / ds_x_km
        return np.hypot(dE_dx, dE_dy).astype(np.float32)

    if y_km is not None and x_km is not None:
        y_2d = _broadcast_grid(y_km, elev.shape, 0, 'y_km')
        x_2d = _broadcast_grid(x_km, elev.shape, 1, 'x_km')
        ds_y_km = np.hypot(np.gradient(y_2d, axis=0), np.gradient(x_2d, axis=0))
        ds_x_km = np.hypot(np.gradient(y_2d, axis=1), np.gradient(x_2d, axis=1))
        if np.any(ds_y_km <= 0) or np.any(ds_x_km <= 0):
            raise ValueError('projected grid spacing must be strictly positive')
        dE_dy = np.gradient(elev, axis=0) / ds_y_km
        dE_dx = np.gradient(elev, axis=1) / ds_x_km
        return np.hypot(dE_dx, dE_dy).astype(np.float32)

    dy = 1.0 if dy_km is None else float(dy_km)
    dx = 1.0 if dx_km is None else float(dx_km)
    if not (np.isfinite(dy) and np.isfinite(dx) and dy > 0 and dx > 0):
        raise ValueError('dy_km and dx_km must be positive finite numbers')
    dE_dy, dE_dx = np.gradient(elev, dy, dx)
    return np.hypot(dE_dx, dE_dy).astype(np.float32)


def terrain_channels(elevation, *, dy_km=None, dx_km=None,
                     lat=None, lon=None, y_km=None, x_km=None):
    """Build normalized 2-channel terrain tensor [elevation, gradient_magnitude]."""
    elevation = np.asarray(elevation, dtype=np.float32)
    slope = terrain_gradient_magnitude(
        elevation, dy_km=dy_km, dx_km=dx_km, lat=lat, lon=lon, y_km=y_km, x_km=x_km
    )

    def normalize(a):
        mean, std = float(a.mean()), float(a.std())
        z = np.clip((a - mean) / (std + 1e-8), -5, 5)
        return (z + 5) / 10

    return np.stack([normalize(elevation), normalize(slope)]).astype(np.float32)
