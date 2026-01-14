import numpy as np
import rasterio
from rasterio.transform import from_origin
import os
from preprocess import PreprocessorEthicalAI
from train import train_ml_ensemble

def create_mock_tifs():
    os.makedirs("data/raw", exist_ok=True)
    # Using small size for speed
    transform = from_origin(-67.5, -9.5, 0.5, 0.5)
    for name, bands in [("sentinel2", 4), ("sentinel1", 1), ("lidar_dtm", 1)]:
        path = f"data/{name}.tif"
        with rasterio.open(path, 'w', driver='GTiff', height=512, width=512, 
                          count=bands, dtype=np.float32, crs="EPSG:31982", transform=transform) as dst:
            for i in range(1, bands + 1):
                dst.write(np.random.rand(512, 512).astype(np.float32), i)
    print("[INFO] Mock TIFs created.")

def test_pipeline():
    create_mock_tifs()
    
    # 1. Preprocess
    print("\n[STEP 1] Running Preprocessing (9-band extraction)...")
    p = PreprocessorEthicalAI(target_resolution=0.5)
    # This script extracts VV, GLCM, NDVI, NDRE, CARI, Slope, TPI, TRI, SVF
    p.process_to_9_bands("data/sentinel2.tif", "data/sentinel1.tif", "data/lidar_dtm.tif", "data/sites.geojson", "data/processed")
    
    # 2. ML Training
    print("\n[STEP 2] Running ML Ensemble Training (RF 500 trees)...")
    train_ml_ensemble("data/processed")
    
    print("\n[PIPELINE VERIFIED] Data extraction and ML training completed successfully.")

if __name__ == "__main__":
    test_pipeline()