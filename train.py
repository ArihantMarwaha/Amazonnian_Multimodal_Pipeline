import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import segmentation_models_pytorch as smp
from dataset import GeoglyphDataset
from tqdm import tqdm
import sklearn.metrics

class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(weight=weight)

    def forward(self, inputs, targets, smooth=1):
        # BCE
        bce_loss = self.bce(inputs, targets)
        
        # Dice
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)
        
        return 0.5 * bce_loss + 0.5 * dice_loss

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    for images, masks in tqdm(loader, desc="Training"):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    return running_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validation"):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item()
            
            # Metrics
            preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy().flatten()
            targets = masks.cpu().numpy().flatten()
            
            all_preds.extend(preds)
            all_targets.extend(targets)
            
    # Calculate Sklearn Metrics
    precision = sklearn.metrics.precision_score(all_targets, all_preds, zero_division=0)
    recall = sklearn.metrics.recall_score(all_targets, all_preds, zero_division=0)
    f1 = sklearn.metrics.f1_score(all_targets, all_preds, zero_division=0)
    iou = sklearn.metrics.jaccard_score(all_targets, all_preds, zero_division=0)
    
    return running_loss / len(loader), precision, recall, f1, iou

def main(data_dir, epochs=50, batch_size=8, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Dataset
    full_dataset = GeoglyphDataset(data_dir)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Model (U-Net with ResNet34 backbone, 5 input channels)
    # Channels: NDVI, NDRE, GLCM, Slope, SVF
    model = smp.Unet(
        encoder_name="resnet34", 
        encoder_weights="imagenet", 
        in_channels=5, 
        classes=1
    )
    model.to(device)
    
    # Optimization
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)
    
    # Logging
    writer = SummaryWriter(log_dir="runs/geoglyph_experiment")
    best_f1 = 0.0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, prec, rec, f1, iou = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"F1: {f1:.4f} | IoU: {iou:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
        
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Metric/F1', f1, epoch)
        writer.add_scalar('Metric/IoU', iou, epoch)
        
        scheduler.step(f1)
        
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved Best Model!")
            
    writer.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to processed chips")
    args = parser.parse_args()
    
    main(args.data_dir)
