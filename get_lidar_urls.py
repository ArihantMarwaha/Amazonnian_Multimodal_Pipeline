import requests
import os

def find_nasa_lidar_tiles(lat, lon, box_size=0.5):
    """
    Queries NASA CMR API for LiDAR granules near the study area.
    """
    url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    
    # Bounding box: westernmost, southernmost, easternmost, northernmost
    bbox = f"{lon-box_size},{lat-box_size},{lon+box_size},{lat+box_size}"
    
    params = {
        "concept_id": "C1569654215-ORNL_DAAC",
        "bounding_box": bbox,
        "page_size": 100
    }
    
    print(f"[INFO] Querying NASA CMR for tiles near Lat: {lat}, Lon: {lon}...")
    response = requests.get(url, params=params)
    
    if response.status_code != 200:
        print(f"[ERROR] API Query failed: {response.status_code}")
        return []

    granules = response.json().get('feed', {}).get('entry', [])
    download_urls = []

    for entry in granules:
        for link in entry.get('links', []):
            if link.get('rel') == 'http://esipfed.org/ns/fedsearch/1.1/data#':
                download_urls.append(link.get('href'))
    
    return download_urls

def save_links_to_file(urls, filename="lidar_download_links.txt"):
    with open(filename, "w") as f:
        for url in urls:
            f.write(url + "\n")
    print(f"[SUCCESS] Saved {len(urls)} download links to {filename}")

if __name__ == "__main__":
    # Paper Study Area: 9S, 67W
    # In Acre, Brazil, coordinates are Latitude -9.0, Longitude -67.0
    lat_center = -9.0
    lon_center = -67.0
    
    urls = find_nasa_lidar_tiles(lat_center, lon_center)
    
    if urls:
        save_links_to_file(urls)
        print("\nNext Steps:")
        print("1. Ensure you have a NASA Earthdata account (https://urs.earthdata.nasa.gov/).")
        print("2. Run the following command in your terminal to download all tiles:")
        print("   wget --user YOUR_USERNAME --ask-password -i lidar_download_links.txt")
    else:
        print("[WARNING] No tiles found. Try increasing the box_size in the script.")
