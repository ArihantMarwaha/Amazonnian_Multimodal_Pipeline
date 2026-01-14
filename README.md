# Ethical AI in the Canopy: Multi-Modal Archaeological Discovery

This repository implements the end-to-end archaeological discovery pipeline described in the research paper **"Ethical AI in the Canopy: A Multi-Modal Deep Learning Framework for Amazonian Archaeological Discovery"** (Marwaha et al., 2026).

## 📌 Project Overview
Between 10,000 and 24,000 pre-Columbian earthworks remain hidden beneath the Amazonian canopy. This framework uses a hybrid ensemble of Deep Learning (U-Net) and Machine Learning (RF/SVM) to detect these geoglyphs using three distinct remote sensing modalities:
1. **LiDAR:** For fine-scale microtopography.
2. **Sentinel-1 (SAR):** For canopy-penetrating textural analysis.
3. **Sentinel-2 (Optical):** For vegetation stress indices (Terra Preta indicators).

---

## 📂 Modular Structure
```text
JupyterProject/
├── src/
│   ├── data/       # LiDAR processing & 9-band multi-modal extraction
│   ├── models/     # U-Net, Random Forest, and SVM fusion logic
│   └── utils/      # Ethical AI (Data Cards) & Geospatial helpers
├── data/
│   ├── raw/        # Input .laz, .tif, and .geojson files
│   └── processed/  # Multi-modal training chips (.npy)
├── models/         # Stored weights (.pth, .joblib)
├── fetch_data.py   # Google Earth Engine data downloader
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Data Acquisition
*   **LiDAR:** Download specific tiles from the [Sustainable Landscapes Brazil](https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1644) dataset.
*   **Satellite:** Run `python fetch_data.py` to pull cloud-masked Sentinel composites via Google Earth Engine.
*   **Ground Truth:** Use the provided KML to GeoJSON conversion tool in `src/utils/geo.py`.

### 3. Pipeline Execution
**Step A: Process LiDAR to 0.5m DTM**
```python
from src.data.processor import MultiModalProcessor
p = MultiModalProcessor()
p.laz_to_dtm("data/raw/input.laz", "data/lidar_dtm.tif")
```

**Step B: Extract 9-Band Multi-Modal Features**
The pipeline extracts: `[VV, GLCM, NDVI, NDRE, CARI, Slope, TPI, TRI, SVF]`
```python
p.extract_9_bands("data/sentinel2.tif", "data/sentinel1.tif", "data/lidar_dtm.tif", "data/sites.geojson", "data/processed")
```

**Step C: Train & Discover**
```python
from src.models.ensemble import GeoglyphEnsemble
model = GeoglyphEnsemble()
model.train(X_train, y_train)
```

---

## ⚖️ Ethical AI & CARE Principles
This implementation operationalizes the **CARE Principles for Indigenous Data Governance** through:
*   **Data Provenance:** Automated Data Card generation (`src/utils/ethics.py`) hashing datasets to ensure a transparent audit trail.
*   **Authority to Control:** The pipeline outputs precise coordinates only to authorized stakeholders, preventing unauthorized looting of cultural heritage.

## 📝 Citation
If you use this code in your research, please cite:
> Marwaha, A., Aggarwal, Y., Phooli, D., & Singhal, A. (2026). *Ethical AI in the Canopy: A Multi-Modal Deep Learning Framework for Amazonian Archaeological Discovery.*
