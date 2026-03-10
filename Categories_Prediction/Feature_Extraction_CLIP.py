import os
import shutil
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from transformers import CLIPProcessor, CLIPModel

# If same folder already exist remove it since while trying , in previous trial there was an error in the code
if os.path.exists('/data/nagendrav/DataSet/CLIPFeatures'):
    shutil.rmtree('/data/nagendrav/DataSet/CLIPFeatures')
os.makedirs('/data/nagendrav/DataSet/CLIPFeatures', exist_ok=True)

# Loading the CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# loading CSV file from 
df = pd.read_csv('filtered_data.csv')

# Extract and save CLIP features of the image
missing_images = []
for i, row in tqdm(df.iterrows(), total=len(df)):
    image_id = row['id']
    image_path = '/data/nagendrav/DataSet/fashion-dataset/fashion-dataset/images'+f"{image_id}.jpg"
    output_path ='/data/nagendrav/DataSet/CLIPFeatures'+f"{image_id}.npy"

    if os.path.exists(image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                features = model.get_image_features(**inputs)

            np.save(output_path, features.cpu().numpy().squeeze())
        except Exception as e:
            print(f"Error processing {image_id}: {e}")
            missing_images.append(image_id)
    else:
        missing_images.append(image_id)

print("Feature extraction is completed and stored in specified folder")
