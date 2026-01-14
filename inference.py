import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
import joblib
import segmentation_models_pytorch as smp
from preprocess import DataPreprocessor
from tqdm import tqdm

class EnsembleInference:
    def __init__(self, unet_path, rf_path, svm_path, device="cuda"):
        self.device = device
        
        # Load U-Net
        self.unet = smp.Unet(encoder_name="resnet34", in_channels=5, classes=1)
        self.unet.load_state_dict(torch.load(unet_path, map_location=device))
        self.unet.to(device)
        self.unet.eval()
        
        # Load ML Models
        self.rf = joblib.load(rf_path)
        self.svm = joblib.load(svm_path)
        
        self.preprocessor = DataPreprocessor() # For feature calc

    def predict_tile(self, tile_stack):
        """
        tile_stack: [5, H, W] numpy array
        Returns: [H, W] probability map
        """
        # U-Net Prediction
        x_tensor = torch.from_numpy(tile_stack).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            unet_out = self.unet(x_tensor)
            unet_prob = torch.sigmoid(unet_out).squeeze().cpu().numpy() # [H, W]
            
        # Flatten for ML
        c, h, w = tile_stack.shape
        flat_features = tile_stack.reshape(c, -1).T # [H*W, 5]
        
        # Handle NaNs
        flat_features = np.nan_to_num(flat_features)
        
        # RF Prediction
        rf_prob = self.rf.predict_proba(flat_features)[:, 1].reshape(h, w)
        
        # SVM Prediction
        svm_prob = self.svm.predict_proba(flat_features)[:, 1].reshape(h, w)
        
        # Ensemble Fusion
        final_prob = (0.5 * unet_prob) + (0.3 * rf_prob) + (0.2 * svm_prob)
        return final_prob

    def run_inference(self, optical_path, sar_path, lidar_path, output_path="predictions.geojson"):
        # We assume the preprocess step for features is done or we do it on the fly.
        # Doing it on the fly for large rasters is best done window-by-window.
        # However, to reuse `DataPreprocessor` logic (which aligns whole scenes), 
        # we will assume the inputs are pre-aligned or we load them fully if RAM allows.
        # For a production pipeline, we'd use rasterio windows.
        # Here, we'll load the full scene (assuming it fits in RAM for this exercise) 
        # and process. If too big, we'd iterate.
        
        print("Loading and aligning rasters...")
        # Re-using the logic from preprocess.py (slightly modified/duplicated for context)
        # In a real refactor, we'd make preprocess methods static or standalone.
        
        # 1. Load Data (Simplified: reusing preprocess logic directly would require writing temporary files)
        # We will manually trigger the feature extraction here.
        lidar_data, profile = self.preprocessor.read_and_resample(lidar_path)
        dtm = lidar_data[0]
        
        opt_data, _ = self.preprocessor.read_and_resample(optical_path, profile)
        if opt_data.shape[0] >= 4:
            ndvi = self.preprocessor.calculate_ndvi(opt_data[2], opt_data[3])
            ndre = self.preprocessor.calculate_ndre(opt_data[1], opt_data[3])
        else:
            ndvi = np.zeros_like(dtm)
            ndre = np.zeros_like(dtm)
            
        sar_data, _ = self.preprocessor.read_and_resample(sar_path, profile)
        glcm = self.preprocessor.calculate_glcm_entropy(sar_data[0])
        
        slope = self.preprocessor.calculate_slope(dtm, 1.0)
        svf = self.preprocessor.calculate_svf(dtm)
        
        stack = np.stack([ndvi, ndre, glcm, slope, svf], axis=0).astype(np.float32)
        stack = np.nan_to_num(stack)
        
        print("Running Sliding Window Inference...")
        _, h, w = stack.shape
        prediction_map = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)
        
        tile_size = 256
        stride = 128
        
        for y in tqdm(range(0, h - tile_size, stride)):
            for x in range(0, w - tile_size, stride):
                chip = stack[:, y:y+tile_size, x:x+tile_size]
                prob = self.predict_tile(chip)
                prediction_map[y:y+tile_size, x:x+tile_size] += prob
                counts[y:y+tile_size, x:x+tile_size] += 1
                
        # Average
        with np.errstate(divide='ignore', invalid='ignore'):
            prediction_map /= counts
        prediction_map = np.nan_to_num(prediction_map)
        
        # Threshold
        binary_mask = (prediction_map > 0.6).astype(np.uint8) # Aggressive threshold
        
        # Polygonize
        print("Vectorizing results...")
        results = (
            {'properties': {'score': v}, 'geometry': s}
            for i, (s, v) in enumerate(
                shapes(binary_mask, mask=binary_mask, transform=profile['transform']))
        )
        
        geometries = list(results)
        if not geometries:
            print("No geoglyphs detected.")
            return

        gdf = gpd.GeoDataFrame.from_features(geometries, crs=profile['crs'])
        gdf.to_file(output_path, driver='GeoJSON')
        print(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    # Example usage
    # inference = EnsembleInference("best_model.pth", "models/rf_model.joblib", "models/svm_model.joblib")
    # inference.run_inference(...)
    pass
