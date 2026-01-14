import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import os

class GeoglyphEnsemble:
    def __init__(self, rf_path=None, svm_path=None):
        self.rf = joblib.load(rf_path) if rf_path else RandomForestClassifier(n_estimators=500, n_jobs=-1)
        self.svm = joblib.load(svm_path) if svm_path else SVC(kernel='rbf', probability=True)

    def train(self, X, y, output_dir="models/ml"):
        os.makedirs(output_dir, exist_ok=True)
        print("[INFO] Training Random Forest (500 trees)...")
        self.rf.fit(X, y)
        joblib.dump(self.rf, os.path.join(output_dir, "rf_500.joblib"))
        
        print("[INFO] Training SVM (RBF)...")
        self.svm.fit(X[::10], y[::10]) # Subsample SVM
        joblib.dump(self.svm, os.path.join(output_dir, "svm_rbf.joblib"))

    def fuse_predict(self, unet_prob, features_9band):
        """Algorithm 1: Stacked Generalization Ensemble Fusion"""
        c, h, w = features_9band.shape
        flat_features = features_9band.reshape(c, -1).T
        
        rf_prob = self.rf.predict_proba(flat_features)[:, 1].reshape(h, w)
        svm_prob = self.svm.predict_proba(flat_features)[:, 1].reshape(h, w)
        
        # Paper Weights: alpha=0.5, beta=0.3, gamma=0.2
        final_score = (0.5 * unet_prob) + (0.3 * rf_prob) + (0.2 * svm_prob)
        return final_score
