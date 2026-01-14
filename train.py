import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from dataset import GeoglyphDataset
from tqdm import tqdm
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import segmentation_models_pytorch as smp
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    # Equation 3: Generalized Dice Loss
    class PaperDiceLoss(nn.Module):
        def __init__(self, smooth=1e-6):
            super().__init__()
            self.smooth = smooth

        def forward(self, y_pred, y_true):
            y_pred = torch.sigmoid(y_pred)
            # Flatten
            y_pred = y_pred.view(-1)
            y_true = y_true.view(-1)
            
            intersection = (y_pred * y_true).sum()
            dice = (2. * intersection + self.smooth) / (y_pred.sum() + y_true.sum() + self.smooth)
            return 1 - dice

    def train_unet(data_dir, epochs=100, device="cuda"):
        dataset = GeoglyphDataset(data_dir)
        train_loader = DataLoader(dataset, batch_size=8, shuffle=True)
        
        # ResNet34 with 9 input channels
        model = smp.Unet("resnet34", in_channels=9, classes=1, encoder_weights="imagenet").to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        criterion = PaperDiceLoss()
        
        best_loss = float('inf')
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            print(f"Loss: {avg_loss:.4f}")
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), "best_unet.pth")
else:
    def train_unet(*args, **kwargs):
        print("[SKIP] PyTorch not available. U-Net training skipped.")

def train_ml_ensemble(data_dir):
    import glob
    img_files = glob.glob(os.path.join(data_dir, "*_img.npy"))
    
    X, y = [], []
    print("Extracting tabular data for RF/SVM...")
    for f in tqdm(img_files[:100]): # Limit for demo speed
        img = np.load(f) # [9, 256, 256]
        mask = np.load(f.replace("_img.npy", "_mask.npy"))
        
        # Pixel-wise sampling
        c, h, w = img.shape
        pixels = img.reshape(c, -1).T
        labels = mask.flatten()
        
        # Subsample to keep it balanced/manageable
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]
        
        # Take all positives, and equal negatives
        sel_idx = np.concatenate([pos_idx, np.random.choice(neg_idx, len(pos_idx))])
        X.append(pixels[sel_idx])
        y.append(labels[sel_idx])
        
    X = np.concatenate(X)
    y = np.concatenate(y)
    
    # 500 Trees as per paper
    print("Training Random Forest (500 trees)...")
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1)
    rf.fit(X, y)
    joblib.dump(rf, "models/rf_500.joblib")
    
    print("Training SVM (RBF Kernel)...")
    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X[::10], y[::10]) # Subsample SVM for speed
    joblib.dump(svm, "models/svm_rbf.joblib")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    # train_unet("data/processed")
    # train_ml_ensemble("data/processed")
    pass