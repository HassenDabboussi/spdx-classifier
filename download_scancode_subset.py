import os
import requests

INDEX_URL = "https://scancode-licensedb.aboutcode.org/index.json"
TARGET_SPDX_FILE = "data/target_licenses.txt"  # Updated for v2.0.0 (47 licenses)
OUT_DIR = "data/raw/licenses/scancode_db/"

os.makedirs(OUT_DIR, exist_ok=True)

# Load target SPDX IDs
with open(TARGET_SPDX_FILE, "r") as f:
    target_spdx = {line.strip() for line in f if line.strip()}

print(f"Target SPDX IDs ({len(target_spdx)}): {target_spdx}")

# Download index
print("Downloading ScanCode index...")
response = requests.get(INDEX_URL)
response.raise_for_status()
index_data = response.json()

print(f"Total entries in ScanCode index: {len(index_data)}")

matched_keys = []

for entry in index_data:
    # Skip entries that are not license definitions
    spdx_key = entry.get("spdx_license_key")
    license_key = entry.get("license_key")

    if not spdx_key or not license_key:
        continue

    if spdx_key in target_spdx:
        matched_keys.append(license_key)

print(f"Matched {len(matched_keys)} ScanCode licenses:")
print(matched_keys)

# Download LICENSE files
for license_key in matched_keys:
    url = f"https://scancode-licensedb.aboutcode.org/{license_key}.LICENSE"
    out_path = os.path.join(OUT_DIR, f"{license_key}.LICENSE")

    print(f"Downloading {license_key}...")
    r = requests.get(url)

    if r.status_code == 200:
        with open(out_path, "wb") as f:
            f.write(r.content)
    else:
        print(f"⚠️ Failed to download {license_key} (HTTP {r.status_code})")

print("✅ Download complete.")
