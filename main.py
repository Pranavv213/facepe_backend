import os
import json
import uuid
import base64

import numpy as np
import cv2
import faiss

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import insightface
from insightface.app import FaceAnalysis

# =========================
# BASE DIR (IMPORTANT FIX)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FAISS_FILE = os.path.join(BASE_DIR, "faiss.index")
META_FILE = os.path.join(BASE_DIR, "metadata.json")

print("\n📁 BASE DIR:", BASE_DIR)

# =========================
# FASTAPI INIT
# =========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# FACE MODEL
# =========================
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640, 640))

# =========================
# FAISS INIT (SAFE LOAD)
# =========================
DIM = 512

if os.path.exists(FAISS_FILE):
    index = faiss.read_index(FAISS_FILE)
    print("✅ FAISS loaded:", index.ntotal, "vectors")
else:
    index = faiss.IndexFlatL2(DIM)
    print("🆕 New FAISS index created")

# =========================
# METADATA INIT (SAFE LOAD)
# =========================
if os.path.exists(META_FILE):
    with open(META_FILE, "r") as f:
        metadata_store = json.load(f)
    print("✅ Metadata loaded:", len(metadata_store))
else:
    metadata_store = []
    print("🆕 New metadata store created")


# =========================
# REQUEST MODELS
# =========================
class MerchantRegister(BaseModel):
    image: str
    upi_id: str

class MatchRequest(BaseModel):
    image: str


# =========================
# UTIL: IMAGE DECODE
# =========================
def decode_image(base64_str):
    try:
        img_data = base64.b64decode(base64_str.split(",")[-1])
        np_arr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except:
        return None


# =========================
# FACE EMBEDDING
# =========================
def get_embedding(image):
    faces = face_app.get(image)

    if len(faces) == 0:
        return None

    return faces[0].embedding.astype("float32")


# =========================
# SAVE EVERYTHING
# =========================
def save_all():
    faiss.write_index(index, FAISS_FILE)

    with open(META_FILE, "w") as f:
        json.dump(metadata_store, f)

    print("💾 Saved FAISS + metadata")


# =========================
# REGISTER MERCHANT
# =========================
@app.post("/register")
def register(data: MerchantRegister):

    image = decode_image(data.image)
    if image is None:
        return {"status": "error", "message": "Invalid image"}

    embedding = get_embedding(image)

    if embedding is None:
        return {"status": "error", "message": "No face detected"}

    merchant_id = str(uuid.uuid4())

    vector = np.array([embedding]).astype("float32")
    index.add(vector)

    metadata_store.append({
        "merchant_id": merchant_id,
        "upi_id": data.upi_id
    })

    save_all()

    return {
        "status": "success",
        "merchant_id": merchant_id,
        "total_users": index.ntotal
    }


# =========================
# MATCH MERCHANT
# =========================
@app.post("/match")
def match(data: MatchRequest):

    image = decode_image(data.image)
    if image is None:
        return {"status": "error", "message": "Invalid image"}

    embedding = get_embedding(image)

    if embedding is None:
        return {"status": "error", "message": "No face detected"}

    query = np.array([embedding]).astype("float32")

    D, I = index.search(query, 1)

    if I[0][0] == -1:
        return {"status": "not_found"}

    idx = int(I[0][0])

    if idx >= len(metadata_store):
        return {"status": "error", "message": "Index mismatch"}

    return {
        "status": "success",
        "distance": float(D[0][0]),
        "merchant": metadata_store[idx]
    }