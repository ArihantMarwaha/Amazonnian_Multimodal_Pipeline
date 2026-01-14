import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
from skimage.feature import graycomatrix, graycoprops
from scipy.ndimage import generic_filter, gaussian_filter
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

class PreprocessorEthicalAI:
    def __init__(self, target_resolution=0.5, tile_size=256, target_crs="EPSG:31982"):
        self.target_res = target_resolution
        self.tile_size = tile_size
        self.target_crs = target_crs

    def read_and_align(self, path, reference_profile=None):
        with rasterio.open(path) as src:
            if reference_profile is None:
                # Use source as reference if no profile provided
                reference_profile = {
                    'crs': src.crs or "EPSG:31982",
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height
                }
                return src.read().astype(np.float32), reference_profile
            
            # Direct resampling to target shape/transform
            data = src.read(
                out_shape=(src.count, reference_profile['height'], reference_profile['width']),
                resampling=Resampling.bilinear
            )
            return data.astype(np.float32), reference_profile

    # --- Feature Calculations ---
    
    def get_tpi(self, dtm, size=5):
        """Topographic Position Index: Elevation - Mean(Neighborhood)"""
        def mean_filter(p): return p.mean()
        tpi = dtm - generic_filter(dtm, mean_filter, size=size)
        return tpi

    def get_tri(self, dtm):
        """Terrain Ruggedness Index: Mean absolute difference between central pixel and neighbors"""
        def tri_filter(p): return np.abs(p - p[len(p)//2]).mean()
        return generic_filter(dtm, tri_filter, size=3)

    def get_svf_proxy(self, dtm):
        """Sky-View Factor Proxy (Positive Openness)"""
        # Simplified: Higher elevation relative to neighbors = higher SVF
        smoothed = gaussian_filter(dtm, sigma=2)
        diff = dtm - smoothed
        return (diff - diff.min()) / (diff.max() - diff.min() + 1e-6)

    def get_cari(self, green, red, red_edge):
        """Chlorophyll Absorption Ratio Index"""
        # Simplified CARI for S2: (RE / Red) * ( (RE - Green) / (RE + Green) )
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = red_edge / (red + 1e-6)
            norm_diff = (red_edge - green) / (red_edge + green + 1e-6)
            cari = ratio * norm_diff
        return np.nan_to_num(cari)

    def get_glcm_entropy(self, sar_band):
        # Quantize and compute entropy via local window
        img_8bit = ((sar_band - sar_band.min()) / (sar_band.max() - sar_band.min() + 1e-6) * 255).astype(np.uint8)
        from skimage.filters.rank import entropy
        from skimage.morphology import disk
        return entropy(img_8bit, disk(5))

    def process_to_9_bands(self, opt_path, sar_path, lidar_path, geojson_path, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Align all to LiDAR 0.5m grid
        lidar_data, profile = self.read_and_align(lidar_path)
        dtm = lidar_data[0]
        
        sar_data, _ = self.read_and_align(sar_path, profile)
        opt_data, _ = self.read_and_align(opt_path, profile)
        
        # 2. Extract 9 Bands
        # SAR (2)
        vv = sar_data[0]
        glcm = self.get_glcm_entropy(vv)
        
        # Optical (3) - Assuming S2 Bands: B3(G), B4(R), B5(RE), B8(NIR)
        # Note: Indexing depends on how user exports from GEE/SentinelHub
        green, red, re, nir = opt_data[0], opt_data[1], opt_data[2], opt_data[3]
        ndvi = (nir - red) / (nir + red + 1e-6)
        ndre = (nir - re) / (nir + re + 1e-6)
        cari = self.get_cari(green, red, re)
        
        # LiDAR (4)
        dy, dx = np.gradient(dtm, self.target_res)
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * (180 / np.pi)
        tpi = self.get_tpi(dtm)
        tri = self.get_tri(dtm)
        svf = self.get_svf_proxy(dtm)
        
        stack = np.stack([vv, glcm, ndvi, ndre, cari, slope, tpi, tri, svf], axis=0).astype(np.float32)
        
        # 3. Labeling (using standard json to avoid geopandas/fiona issues)
        import json
        with open(geojson_path) as f:
            geojson_data = json.load(f)
            
        # Buffer points (50m) to create polygons if they are points
        shapes = []
        from shapely.geometry import shape
        from rasterio import features
        
        for feature in geojson_data['features']:
            geom = shape(feature['geometry'])
            # Buffer by 50m to create a polygon for the U-Net mask
            poly = geom.buffer(50) 
            shapes.append((poly, 1))

        mask = features.rasterize(
            shapes, 
            out_shape=(profile['height'], profile['width']), 
            transform=profile['transform']
        )
        
        # 4. Chip Generation (256x256)
        self.save_chips(stack, mask, output_dir)

    def save_chips(self, stack, mask, output_dir):
        c, h, w = stack.shape
        stride = 128
        idx = 0
        for y in range(0, h - 256, stride):
            for x in range(0, w - 256, stride):
                img_chip = stack[:, y:y+256, x:x+256]
                mask_chip = mask[y:y+256, x:x+256]
                
                if np.any(mask_chip): # Prioritize samples with geoglyphs
                    np.save(os.path.join(output_dir, f"pos_{idx}_img.npy"), img_chip)
                    np.save(os.path.join(output_dir, f"pos_{idx}_mask.npy"), mask_chip)
                    idx += 1
                elif np.random.random() < 0.1: # Subsample background
                    np.save(os.path.join(output_dir, f"neg_{idx}_img.npy"), img_chip)
                    np.save(os.path.join(output_dir, f"neg_{idx}_mask.npy"), mask_chip)
                    idx += 1
        print(f"Total chips generated: {idx}")

if __name__ == "__main__":
    pass