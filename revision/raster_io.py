"""Read and write single-band GeoTIFFs with rasterio if it is installed,
otherwise with tifffile (geo-referencing is then read from the GeoTIFF tags,
and written rasters carry no geo-referencing)."""
import numpy as np


def read(path):
    """Return (array, grid). grid = dict(shape, transform, crs, nodata)."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read(1)
            t = src.transform
            grid = {"shape": arr.shape, "transform": (t.a, t.b, t.c, t.d, t.e, t.f),
                    "crs": src.crs.to_string() if src.crs else None, "nodata": src.nodata,
                    "profile": dict(src.profile)}
        return arr, grid
    except ImportError:
        pass
    import tifffile
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        arr = page.asarray()
        if arr.ndim == 3:
            arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
        tags = {t.name: t.value for t in page.tags.values()}
    scale = tags.get("ModelPixelScaleTag")
    tie = tags.get("ModelTiepointTag")
    transform = None
    if scale is not None and tie is not None:
        sx, sy = float(scale[0]), float(scale[1])
        i, j, x, y = float(tie[0]), float(tie[1]), float(tie[3]), float(tie[4])
        transform = (sx, 0.0, x - i * sx, 0.0, -sy, y + j * sy)
    crs = None
    geokeys = tags.get("GeoKeyDirectoryTag")
    if geokeys is not None:
        g = list(geokeys)
        for k in range(4, len(g), 4):
            if g[k] in (3072, 2048):          # projected / geographic CRS code
                crs = f"EPSG:{g[k + 3]}"
    nodata = tags.get("GDAL_NODATA")
    nodata = float(str(nodata).strip("\x00")) if nodata not in (None, "") else None
    return arr, {"shape": arr.shape, "transform": transform, "crs": crs, "nodata": nodata, "profile": None}


def write(path, arr, grid):
    """Write a single-band raster (any dtype) on the grid of `grid` (from read())."""
    try:
        import rasterio
        profile = dict(grid["profile"])
        profile.update(dtype=str(arr.dtype), count=1, compress="deflate", nodata=None)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr, 1)
        return
    except (ImportError, TypeError):
        pass
    import tifffile
    extratags = []
    t = grid.get("transform")
    if t is not None:
        extratags = [(33550, "d", 3, (t[0], -t[4], 0.0), False),
                     (33922, "d", 6, (0, 0, 0, t[2], t[5], 0), False)]
        crs = grid.get("crs") or ""
        if crs.startswith("EPSG:"):
            extratags.append((34735, "H", 8, (1, 1, 0, 1, 3072, 0, 1, int(crs[5:])), False))
    tifffile.imwrite(path, arr, compression="zlib", extratags=extratags)


def same_grid(g1, g2, tol=1e-6):
    if g1["shape"] != g2["shape"]:
        return False
    if g1["transform"] is None or g2["transform"] is None:
        return g1["transform"] is g2["transform"]
    return all(abs(a - b) <= tol * max(1.0, abs(a)) for a, b in zip(g1["transform"], g2["transform"]))
