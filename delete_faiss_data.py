import os

# =========================
# FILES IN YOUR PROJECT
# =========================
FAISS_FILE = "faiss.index"
META_FILE = "metadata.json"

print("\n⚠️ This will DELETE all FAISS data + merchant data!")

confirm = input("Type DELETE to confirm: ")

if confirm != "DELETE":
    print("❌ Cancelled")
    exit()

# =========================
# DELETE FAISS INDEX
# =========================
if os.path.exists(FAISS_FILE):
    os.remove(FAISS_FILE)
    print("🗑️ Deleted:", FAISS_FILE)
else:
    print("ℹ️ Not found:", FAISS_FILE)

# =========================
# DELETE METADATA
# =========================
if os.path.exists(META_FILE):
    os.remove(META_FILE)
    print("🗑️ Deleted:", META_FILE)
else:
    print("ℹ️ Not found:", META_FILE)

print("\n✅ All FAISS data cleared successfully")
print("👉 Restart main.py and re-register merchants")