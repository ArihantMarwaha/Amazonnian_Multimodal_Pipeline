import requests

def find_tiles_unfiltered():
    url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    
    # Get the first 100 tiles to see what the naming convention is
    params = {
        "concept_id": "C1569654215-ORNL_DAAC",
        "page_size": 100
    }
    
    print("[INFO] Fetching first 100 granules from collection C1569654215-ORNL_DAAC...")
    response = requests.get(url, params=params)
    
    if response.status_code == 200:
        granules = response.json().get('feed', {}).get('entry', [])
        print(f"[INFO] Received {len(granules)} granules.")
        
        # Look for anything containing "Acre" or "-9_" (latitude) or "-67_" (longitude)
        found = False
        for entry in granules:
            title = entry.get('title', '').lower()
            if 'acre' in title or '-9_' in title or '-67_' in title:
                for link in entry.get('links', []):
                    if link.get('rel') == 'http://esipfed.org/ns/fedsearch/1.1/data#' and link.get('href').endswith('.laz'):
                        print(f"MATCH FOUND: {entry.get('title')} -> {link.get('href')}")
                        found = True
        
        if not found:
            print("[INFO] No matches for 'Acre' in the first 100 titles. Printing first 5 titles to check naming convention:")
            for e in granules[:5]:
                print(f" - {e.get('title')}")
                
        print("\n[DIRECT ACCESS] If API search fails, browse files directly here:")
        print("https://daac.ornl.gov/daacdata/cms/LiDAR_Forest_Inventory_Brazil/data/")
    else:
        print(f"[ERROR] API failed: {response.status_code}")

if __name__ == "__main__":
    find_tiles_unfiltered()
