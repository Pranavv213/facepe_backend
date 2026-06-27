import os
import json
import faiss
import numpy as np

# =========================
# FILE PATHS
# =========================
FAISS_FILE = "faiss.index"
META_FILE = "metadata.json"

# =========================
# LOAD FAISS INDEX
# =========================
if not os.path.exists(FAISS_FILE):
    print("❌ FAISS index not found")
    exit()

index = faiss.read_index(FAISS_FILE)

print("\n✅ FAISS loaded successfully")
print("Total vectors:", index.ntotal)

# =========================
# LOAD METADATA
# =========================
if not os.path.exists(META_FILE):
    print("❌ Metadata file not found")
    exit()

with open(META_FILE, "r") as f:
    metadata = json.load(f)

print("\n✅ Metadata loaded successfully")
print("Total records:", len(metadata))

# =========================
# DISPLAY ALL DATA
# =========================
print("\n==============================")
print("      MERCHANT DATABASE")
print("==============================\n")

for i in range(index.ntotal):
    try:
        vector = index.reconstruct(i)  # get embedding
        meta = metadata[i]

        print(f"🔹 INDEX: {i}")
        print(f"   Merchant ID : {meta['merchant_id']}")
        print(f"   UPI ID       : {meta['upi_id']}")
        print(f"   Vector size  : {len(vector)}")
        print("-" * 40)

    except Exception as e:
        print(f"⚠️ Error reading index {i}: {e}")