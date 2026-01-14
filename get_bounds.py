import rasterio
from pyproj import Transformer
import sys

def get_wgs84_bounds(tif_path):
    with rasterio.open(tif_path) as src:
        bounds = src.bounds
        crs = src.crs
        
        if not crs:
            print("[WARNING] No CRS found in TIF. Assuming EPSG:31982 (Acre UTM).")
            crs = "EPSG:31982"
            
        try:
            transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            lon_min, lat_min = transformer.transform(bounds.left, bounds.bottom)
            lon_max, lat_max = transformer.transform(bounds.right, bounds.top)
            
            coords = [
                [lon_min, lat_min],
                [lon_max, lat_min],
                [lon_max, lat_max],
                [lon_min, lat_max],
                [lon_min, lat_min]
            ]
            
            print("\n--- COORDINATES FOR Google Earth Engine ---")
            print(f"Bounding Box: {coords}")
            print("\n--- CENTER POINT ---")
            print(f"Lat: {(lat_min+lat_max)/2:.6f}, Lon: {(lon_min+lon_max)/2:.6f}")
            
        except Exception as e:
            print(f"[ERROR] Transformation failed: {e}")
            # Manual fallback print for the raw UTM coords
            print(f"Raw Bounds: {bounds}")

if __name__ == "__main__":
    get_wgs84_bounds("data/lidar_dtm.tif")