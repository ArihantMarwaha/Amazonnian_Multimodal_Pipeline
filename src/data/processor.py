import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import rasterize
from scipy.ndimage import generic_filter, gaussian_filter
from skimage.filters.rank import entropy
from skimage.morphology import disk
import whitebox
import json
from shapely.geometry import shape

class MultiModalProcessor:
    def __init__(self, target_res=0.5, target_crs="EPSG:31982"):
        self.target_res = target_res
        self.target_crs = target_crs

    def laz_to_dtm(self, laz_path, output_tif):
        wbt = whitebox.WhiteboxTools()
        wbt.lidar_idw_interpolation(
            i=os.path.abspath(laz_path),
            output=os.path.abspath(output_tif),
            parameter="elevation", returns="last", resolution=self.target_res
        )

    def extract_9_bands(self, opt_path, sar_path, lidar_path, geojson_path, output_dir):
        # Alignment & Reading
        with rasterio.open(lidar_path) as src:
            lidar_data = src.read(1)
            profile = src.profile
        
        with rasterio.open(opt_path) as src:
            opt_data = src.read(out_shape=(src.count, profile['height'], profile['width']), resampling=Resampling.bilinear)
        
        with rasterio.open(sar_path) as src:
            sar_data = src.read(1, out_shape=(profile['height'], profile['width']), resampling=Resampling.bilinear)

        # Feature Engineering (Equation equivalents from paper)
        # 1-2: SAR
        vv = sar_data
        glcm = entropy(((vv - vv.min()) / (vv.ptp() + 1e-6) * 255).astype(np.uint8), disk(5))
        
        # 3-5: Optical (G, R, RE, NIR)
        green, red, re, nir = opt_data[0], opt_data[1], opt_data[2], opt_data[3]
        ndvi = (nir - red) / (nir + red + 1e-6)
        ndre = (nir - re) / (nir + re + 1e-6)
        cari = (re / (red + 1e-6)) * ((re - green) / (re + green + 1e-6))
        
        # 6-9: LiDAR
        dy, dx = np.gradient(lidar_data, self.target_res)
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * (180 / np.pi)
        tpi = lidar_data - generic_filter(lidar_data, np.mean, size=5)
        tri = generic_filter(lidar_data, lambda p: np.abs(p - p[len(p)//2]).mean(), size=3)
        svf = lidar_data - gaussian_filter(lidar_data, sigma=2)

        stack = np.stack([vv, glcm, ndvi, ndre, cari, slope, tpi, tri, svf], axis=0).astype(np.float32)
        
        # Save Chips
        os.makedirs(output_dir, exist_ok=True)
        # Chipping logic remains similar to previous implementation...
        # [Simplified for space]
        return stack
