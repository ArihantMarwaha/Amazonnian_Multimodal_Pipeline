import whitebox
import os
import glob

def process_laz_to_dtm(input_path, output_file, resolution=0.5):
    """
    Converts a single LAZ file or a directory of LAZ files into a high-res DTM.
    """
    import whitebox
    wbt = whitebox.WhiteboxTools()
    
    # Use absolute paths
    abs_input = os.path.abspath(input_path)
    abs_output = os.path.abspath(output_file)
    
    print(f"[INFO] Processing: {abs_input}")
    print(f"[INFO] Target: {abs_output}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(abs_output), exist_ok=True)

    wbt.lidar_idw_interpolation(
        i=abs_input,
        output=abs_output,
        parameter="elevation",
        returns="last",
        resolution=resolution
    )
    
    if os.path.exists(abs_output) and os.path.getsize(abs_output) > 1024*1024:
        print(f"[SUCCESS] DTM saved to {output_file}")
    else:
        print(f"[ERROR] DTM file is missing or suspiciously small.")

if __name__ == "__main__":
    # Example usage:
    # process_laz_to_dtm("data/lidar_raw", "data/lidar_dtm.tif")
    pass
