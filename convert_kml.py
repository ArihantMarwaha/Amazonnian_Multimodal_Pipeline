import xml.etree.ElementTree as ET
import json
import os
import re

def parse_coords(coord_str):
    """Robustly parse coordinate strings from KML."""
    parts = re.split(r'[,\s]+', coord_str.strip())
    parts = [p for p in parts if p]
    if len(parts) >= 2:
        try:
            val1 = float(parts[0])
            val2 = float(parts[1])
            # Acre check: Lon ~ -67, Lat ~ -9
            if -80 < val1 < -60 and -20 < val2 < 0:
                return val1, val2 # Lon, Lat
            elif -20 < val1 < 0 and -80 < val2 < -60:
                return val2, val1 # Lat, Lon -> Lon, Lat
            else:
                return val1, val2
        except ValueError:
            return None, None
    return None, None

def convert_kml_to_geojson(kml_path, output_path):
    print(f"Parsing {kml_path}...")
    tree = ET.parse(kml_path)
    root = tree.getroot()
    ns = {'kml': 'http://www.opengis.net/kml/2.2'}
    
    features = []
    for pm in root.findall('.//kml:Placemark', ns):
        name_node = pm.find('kml:name', ns)
        name = name_node.text if name_node is not None else "Unnamed"
        
        coord_node = pm.find('.//kml:coordinates', ns)
        if coord_node is not None:
            lon, lat = parse_coords(coord_node.text)
            if lon is not None:
                # Filter for Acre study area
                if -12 < lat < -7 and -70 < lon < -65:
                    feature = {
                        "type": "Feature",
                        "properties": {"name": name},
                        "geometry": {
                            "type": "Point",
                            "coordinates": [lon, lat]
                        }
                    }
                    features.append(feature)

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    with open(output_path, 'w') as f:
        json.dump(geojson, f, indent=4)
    
    print(f"Success! Saved {len(features)} points to {output_path}")

if __name__ == "__main__":
    convert_kml_to_geojson("data/amazon_geoglyphs.kml", "data/sites.geojson")
