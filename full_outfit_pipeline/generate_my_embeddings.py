import os
import sys
import pickle
import json
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
from ..models.load import load_model
from ..data.datatypes import FashionItem

#paths setup
json_file = "/content/image_predictions (2).json"
image_folder = "/content/DATASET/DATASET/Men"
output_path = "/content/my_clip_embeddings (3).pkl"

# Load descriptions from JSON
with open(json_file, "r") as f:
    item_descriptions = json.load(f)

# Load model
model = load_model(model_type="clip")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# Encode items
ids = []
embeddings = []
for item in tqdm(item_descriptions, desc="Extract embeddings"):
    item_id = item["id"]
    item_type= item["articleType"]
    image_path = os.path.join(image_folder, f"{item_id}.jpg")

    if not os.path.exists(image_path):
        print(f"Skipping {item_id}, image not found.")
        continue

    try:
        item_image = Image.open(image_path).convert("RGB")
        item_object = FashionItem(item_id=item_id, image=item_image, description=item_type)

        with torch.no_grad():
            embed = model.precompute_clip_embedding([item_object])[0]
            ids.append(item_id)
            embeddings.append(embed)

    except Exception as e:
        print(f"Failed to process {item_id}: {e}")
#Save to pickle
if embeddings:
    embeddings = np.stack(embeddings)
    with open(output_path, "wb") as f:
        pickle.dump({"ids": ids, "embeddings": embeddings}, f)
    print(f"\n Saved embeddings to {output_path}")
else:
    print("\nNo embeddings were saved. Check for missing images or errors.")
