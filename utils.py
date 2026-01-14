import hashlib
import datetime
import json
import platform
import os
import sys

def generate_data_card(data_dirs, model_version, output_path="data_card.json"):
    """
    Generates a Data Card listing training data hashes, date, and system info.
    Satisfies CARE principles for reproducibility.
    """
    data_card = {
        "timestamp": datetime.datetime.now().isoformat(),
        "model_version": model_version,
        "system_info": {
            "platform": platform.platform(),
            "python_version": sys.version,
        },
        "data_provenance": {}
    }

    # Calculate hashes for data directories (listing files and their sizes/times as proxy or full hash)
    # For speed, we'll hash the list of filenames and their modification times
    for label, dir_path in data_dirs.items():
        if os.path.exists(dir_path):
            file_hashes = []
            for root, _, files in os.walk(dir_path):
                for file in files:
                    filepath = os.path.join(root, file)
                    # Simple hash of filepath + mtime + size
                    stat = os.stat(filepath)
                    unique_str = f"{filepath}{stat.st_mtime}{stat.st_size}"
                    file_hashes.append(hashlib.sha256(unique_str.encode()).hexdigest())
            
            # Master hash for the directory
            dir_hash = hashlib.sha256("".join(sorted(file_hashes)).encode()).hexdigest()
            data_card["data_provenance"][label] = {
                "path": dir_path,
                "content_hash": dir_hash,
                "file_count": len(file_hashes)
            }
        else:
             data_card["data_provenance"][label] = "Directory not found"

    with open(output_path, "w") as f:
        json.dump(data_card, f, indent=4)
    
    print(f"[INFO] Data Card generated at {output_path}")

def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
