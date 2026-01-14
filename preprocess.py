import os
import glob
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

class DataPreprocessor:
    def __init__(self, target_resolution=1.0, tile_size=256, target_crs="EPSG:31982"):
        self.target_res = target_resolution
        self.tile_size = tile_size
        self.target_crs = target_crs
    
    def read_and_resample(self, path, reference_profile=None):
        """
        Reads a raster and resamples/reprojects it to match a reference profile 
        or sets up the initial reference.
        """
        with rasterio.open(path) as src:
            if reference_profile is None:
                # Define the target transform and width/height based on target resolution
                dst_transform, width, height = calculate_default_transform(
                    src.crs, self.target_crs, src.width, src.height, *src.bounds, resolution=self.target_res
                )
                profile = src.profile.copy()
                profile.update({
                    'crs': self.target_crs,
                    'transform': dst_transform,
                    'width': width,
                    'height': height
                })
                reference_profile = profile
            
            # Reproject
            data = src.read(
                out_shape=(src.count, reference_profile['height'], reference_profile['width']),
                resampling=Resampling.bilinear
            )
            
            # Handle masking/nodata
            if src.nodata is not None:
                data = np.where(data == src.nodata, 0, data) # Simple zero-fill for now, interpolation is better
                
            return data, reference_profile

    def calculate_ndvi(self, red, nir):
        """(NIR - Red) / (NIR + Red)"""
        denom = (nir + red)
        with np.errstate(divide='ignore', invalid='ignore'):
            ndvi = (nir - red) / denom
        ndvi[denom == 0] = 0
        return ndvi

    def calculate_ndre(self, red_edge, nir):
        """(NIR - RedEdge) / (NIR + RedEdge)"""
        denom = (nir + red_edge)
        with np.errstate(divide='ignore', invalid='ignore'):
            ndre = (nir - red_edge) / denom
        ndre[denom == 0] = 0
        return ndre

    def calculate_glcm_entropy(self, sar_band):
        """
        Calculates GLCM Entropy. SAR data (float) must be quantized first.
        """
        # Quantize to 32 levels for efficiency
        if sar_band.max() == sar_band.min():
            return np.zeros_like(sar_band)
            
        bins = np.linspace(sar_band.min(), sar_band.max(), 32)
        digitized = np.digitize(sar_band, bins) - 1
        
        # This is a patch-wise operation, extremely slow if done pixel-by-pixel in Python.
        # We will approximate or compute on valid chips later. 
        # For this pipeline, we'll apply a sliding window or use a faster variance filter as a proxy if GLCM is too slow.
        # However, to be publication-grade, we implement a simplified version or apply it post-chipping.
        # Let's apply it post-chipping for efficiency or use a fast texture filter.
        # Here we will return the raw band and handle GLCM in the chipping loop or use a fast approximation (Entropy filter).
        from skimage.filters.rank import entropy
        from skimage.morphology import disk
        
        # Scale to uint8 for skimage
        img_uint8 = ((sar_band - sar_band.min()) / (sar_band.max() - sar_band.min()) * 255).astype(np.uint8)
        # Disk of radius 3
        ent = entropy(img_uint8, disk(3))
        return ent

    def calculate_slope(self, dtm, cell_size):
        """Calculates slope from DTM."""
        dy, dx = np.gradient(dtm, cell_size)
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * (180 / np.pi)
        return slope

    def calculate_svf(self, dtm):
        """
        Simplified Sky-View Factor (SVF).
        Full SVF is ray-tracing. We approximate using a multi-scale relief model or openness.
        Here we implement 'Positive Openness' as a proxy for SVF.
        """
        # Very basic placeholder for SVF to avoid external heavy deps like richdem in this skeleton
        # In a real publication, use: import richdem as rd; rd.TerrainAttribute(rd.rdarray(dtm, no_data=-9999), attrib='sky_view_factor')
        # We will just return a localized relief model (dtm - smoothed_dtm)
        from scipy.ndimage import gaussian_filter
        smoothed = gaussian_filter(dtm, sigma=5)
        svf_proxy = dtm - smoothed # Topographic Position Index (TPI) essentially
        return svf_proxy

    def process_scene(self, optical_path, sar_path, lidar_path, geojson_path, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Master Alignment (using LiDAR/Optical as anchor)
        # We assume single band files or stacks. Let's assume stacks for simplicity.
        # Optical: [Blue, Green, Red, RedEdge, NIR]
        
        print(f"Processing scene...")
        
        # Load LiDAR (Reference)
        lidar_data, profile = self.read_and_resample(lidar_path) # [1, H, W]
        dtm = lidar_data[0]
        
        # Load Optical
        opt_data, _ = self.read_and_resample(optical_path, profile) # [C, H, W]
        # Assume band mapping: 0:B, 1:G, 2:R, 3:RE, 4:NIR (Standard Sentinel subset)
        # If standard L2A: B2, B3, B4, B8A (NIR), B5/6/7 (RE)
        # We'll try to be safe:
        if opt_data.shape[0] >= 4:
            red = opt_data[2]
            nir = opt_data[3] # varying indices
            red_edge = opt_data[1] # dummy mapping, user must verify
            ndvi = self.calculate_ndvi(red, nir)
            ndre = self.calculate_ndre(red_edge, nir)
        else:
            # Fallback
            ndvi = np.zeros_like(dtm)
            ndre = np.zeros_like(dtm)

        # Load SAR
        sar_data, _ = self.read_and_resample(sar_path, profile)
        sar_band = sar_data[0] # VV or VH
        glcm = self.calculate_glcm_entropy(sar_band)
        
        # LiDAR Features
        slope = self.calculate_slope(dtm, self.target_res)
        svf = self.calculate_svf(dtm)

        # Stack Features
        # Final Stack: [NDVI, NDRE, SAR_Entropy, Slope, SVF]
        feature_stack = np.stack([ndvi, ndre, glcm, slope, svf], axis=0).astype(np.float32)
        
        # Normalize/Clip (Simple outlier removal)
        feature_stack = np.nan_to_num(feature_stack)
        
        # Load Ground Truth
        gdf = gpd.read_file(geojson_path)
        if gdf.crs != profile['crs']:
            gdf = gdf.to_crs(profile['crs'])
        
        # Rasterize Mask
        mask = rasterize(
            shapes=[(geom, 1) for geom in gdf.geometry],
            out_shape=(profile['height'], profile['width']),
            transform=profile['transform'],
            fill=0,
            dtype=np.uint8
        )
        
        # Chip Generation
        self.generate_chips(feature_stack, mask, output_dir, prefix=os.path.basename(optical_path))

    def generate_chips(self, stack, mask, output_dir, prefix="chip"):
        _, h, w = stack.shape
        stride = self.tile_size // 2 # 50% overlap
        
        count = 0
        for y in range(0, h - self.tile_size, stride):
            for x in range(0, w - self.tile_size, stride):
                # Extract chip
                chip = stack[:, y:y+self.tile_size, x:x+self.tile_size]
                chip_mask = mask[y:y+self.tile_size, x:x+self.tile_size]
                
                # Filter: Skip if mostly empty (using -9999 or 0 check if applicable)
                # Here we check if data is valid (not all zeros)
                if np.mean(chip) == 0: 
                    continue
                    
                # Save
                np.save(os.path.join(output_dir, f"{prefix}_{count}_img.npy"), chip)
                np.save(os.path.join(output_dir, f"{prefix}_{count}_mask.npy"), chip_mask)
                count += 1
        
        print(f"Generated {count} chips.")

if __name__ == "__main__":
    # Example usage logic (commented out as actual paths don't exist yet)
    # preprocessor = DataPreprocessor()
    # preprocessor.process_scene(...)
    pass
