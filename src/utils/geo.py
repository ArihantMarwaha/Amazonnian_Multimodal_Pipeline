import xml.etree.ElementTree as ET
import json
import re
from pyproj import Transformer
from shapely.geometry import Point

def parse_kml_to_geojson(kml_path, output_path):
    """Robustly parses KML geoglyphs and filters for Acre AOI."""
    tree = ET.parse(kml_path)
    root = tree.getroot()
    ns = {'kml': 'http://www.opengis.net/kml/2.2'}
    
    features = []
    for pm in root.findall('.//kml:Placemark', ns):
        coord_node = pm.find('.//kml:coordinates', ns)
        if coord_node is not None:
            parts = re.split(r'[,\s]+', coord_node.text.strip())
            if len(parts) >= 2:
                lon, lat = float(parts[0]), float(parts[1])
                # Filter for Acre region
                if -12 < lat < -7 and -70 < lon < -65:
                    features.append({
                        "type": "Feature",
                        "properties": {"name": pm.find('kml:name', ns).text if pm.find('kml:name', ns) is not None else "Unnamed"},
                        "geometry": {"type": "Point", "coordinates": [lon, lat]}
                    })

    with open(output_path, 'w') as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, indent=4)

def get_wgs84_bounds(bounds, src_crs):
    """Transforms UTM or other bounds to WGS84 for GEE."""
    transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    lon_min, lat_min = transformer.transform(bounds.left, bounds.bottom)
    lon_max, lat_max = transformer.transform(bounds.right, bounds.top)
    return [[lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max], [lon_min, lat_max], [lon_min, lat_min]]
