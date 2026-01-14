import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import glob
from tqdm import tqdm

def load_tabular_data(data_dir):
    """
    Loads chips and flattens them into pixel-wise vectors for ML models.
    WARNING: This can be memory intensive. For a prototype, we subsample.
    """
    img_paths = sorted(glob.glob(os.path.join(data_dir, "*_img.npy")))
    mask_paths = sorted(glob.glob(os.path.join(data_dir, "*_mask.npy")))
    
    X_list = []
    y_list = []
    
    print("Loading data for ML training...")
    # Subsample 10% of chips to save memory for this demo
    for i in tqdm(range(0, len(img_paths), 10)):
        img = np.load(img_paths[i]) # [5, 256, 256]
        mask = np.load(mask_paths[i]) # [256, 256]
        
        # Reshape to pixels
        # img: (5, H, W) -> (H*W, 5)
        pixels = img.reshape(5, -1).T
        labels = mask.flatten()
        
        # Filter out 0 (background) if we only care about object vs background, 
        # but here 0 is background and 1 is geoglyph. 
        # We need both.
        
        # Further subsample pixels per chip (e.g., take 1000 pixels)
        indices = np.random.choice(len(labels), 1000, replace=False)
        X_list.append(pixels[indices])
        y_list.append(labels[indices])
        
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    
    return X, y

def train_ml_models(data_dir, output_dir="models"):
    os.makedirs(output_dir, exist_ok=True)
    
    X, y = load_tabular_data(data_dir)
    print(f"Training data shape: {X.shape}")
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
    
    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train, y_train)
    print("RF Report:")
    print(classification_report(y_val, rf.predict(X_val)))
    joblib.dump(rf, os.path.join(output_dir, "rf_model.joblib"))
    
    # SVM (Linear for speed, or RBF with subsample)
    # SVM is very slow on large data. We'll use a linear SVM or SGDClassifier
    print("Training SVM...")
    svm = SVC(kernel='linear', probability=True, class_weight='balanced', cache_size=1000)
    # Train on smaller subset for SVM speed
    idx = np.random.choice(len(X_train), min(10000, len(X_train)), replace=False)
    svm.fit(X_train[idx], y_train[idx])
    joblib.dump(svm, os.path.join(output_dir, "svm_model.joblib"))
    
    print("ML Models saved.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    args = parser.parse_args()
    
    train_ml_models(args.data_dir)
