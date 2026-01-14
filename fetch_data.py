import ee
import geemap
import os

def fetch_sentinel_data(aoi_coords, project_id, output_prefix="data/sentinel"):
    """
    Downloads real Sentinel-1 and Sentinel-2 composites from Google Earth Engine.
    Aligned with the 'Ethical AI in the Canopy' methodology.
    """
    try:
        print(f"[INFO] Initializing Google Earth Engine with project: {project_id}")
        ee.Initialize(project=project_id)
    except Exception as e:
        print(f"[INFO] Initialization failed: {e}. Attempting authentication...")
        ee.Authenticate()
        ee.Initialize(project=project_id)

    # Define Area of Interest
    aoi = ee.Geometry.Polygon(aoi_coords)

    # 1. Sentinel-2 Optical (Cloud Masked Composite)
    def mask_clouds(image):
        qa = image.select('QA60')
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
               qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        return image.updateMask(mask).divide(10000)

    print("[INFO] Querying Sentinel-2 (Optical) for 2023...")
    s2_collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                     .filterBounds(aoi)
                     .filterDate('2023-01-01', '2023-12-31')
                     .map(mask_clouds))
    
    # Median composite provides a clear, cloud-free view
    s2_median = s2_collection.median().clip(aoi).select(['B3', 'B4', 'B5', 'B8'])
    
    # 2. Sentinel-1 SAR (VV Polarization)
    print("[INFO] Querying Sentinel-1 (SAR) VV Polarization...")
    s1_collection = (ee.ImageCollection("COPERNICUS/S1_GRD")
                     .filterBounds(aoi)
                     .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                     .filter(ee.Filter.eq('instrumentMode', 'IW')))
    
    s1_median = s1_collection.median().clip(aoi).select('VV')

    # Export to GeoTIFF (These will replace the mock data)
    print(f"[INFO] Exporting Sentinel-2 to {output_prefix}2.tif...")
    geemap.ee_export_image(s2_median, filename=f"{output_prefix}2.tif", scale=10, region=aoi)
    
    print(f"[INFO] Exporting Sentinel-1 to {output_prefix}1.tif...")
    geemap.ee_export_image(s1_median, filename=f"{output_prefix}1.tif", scale=10, region=aoi)
    
    print("[SUCCESS] Real satellite data acquired. You can now rerun the training!")

if __name__ == "__main__":
    # Project ID provided by user
    MY_PROJECT = "amazon-pipeline"
    
    # Coordinates aligned with RIB_A01 LiDAR tile
    # Derived from UTM 656000, 8899999
    acre_aoi = [
        [-67.58, -9.945], 
        [-67.565, -9.945], 
        [-67.565, -9.935], 
        [-67.58, -9.935], 
        [-67.58, -9.945]
    ]
    
    fetch_sentinel_data(acre_aoi, MY_PROJECT)