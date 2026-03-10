import json
import torch
import pickle
import matplotlib.pyplot as plt
import argparse
import os

from ..data.datasets.polyvore import load_metadata, load_item
from ..models.load import load_model
from ..data.datatypes import FashionItem, FashionCompatibilityQuery
#path setup
def main(index):
    test_json_path = '/content/outfit-transformer/datasets/polyvore/disjoint/compatibility/test.json'
    dataset_dir = '/content/outfit-transformer/datasets/polyvore'
    embedding_pkl_path = '/content/outfit-transformer/datasets/polyvore_0.pkl'
    checkpoint_path = '/content/outfit-transformer/checkpoints/NonDisjoint/Compatibility/epoch_55.pth'
    output_img_path = f'/content/outfit_{index}.jpg'
    # Load test JSON
    with open(test_json_path, 'r') as f:
        test_data = json.load(f)
    data_point = test_data[index]
    print(f"Selected test index {index}: {data_point}")

    # Load metadata & embeddings
    metadata = load_metadata(dataset_dir)

    with open(embedding_pkl_path, 'rb') as f:
        e_data = pickle.load(f)
    embedding_dict = {}
    for i in range(len(e_data['ids'])):
        item_id = e_data['ids'][i]
        emb = e_data['embeddings'][i]
        embedding_dict[item_id] = emb


    # Load fashion items
    outfit= []
    for item_id in data_point["question"]:
        item = load_item(dataset_dir, metadata, item_id, load_image=True, embedding_dict=embedding_dict)
        outfit.append(item)

    # Build query
    query = [FashionCompatibilityQuery(outfit=outfit)]
    label = data_point["label"]

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(model_type='clip', checkpoint=checkpoint_path)
    model.eval().to(device)

    # Predict
    with torch.no_grad():
        score = model(query, use_precomputed_embedding=True)
        pred_score = score.item()
        print(f"Compatibility Score: {pred_score:.4f} | Ground Truth Label: {label}")

    # Plot & save outfit with score overlay
    fig, axes = plt.subplots(1, len(outfit), figsize=(3 * len(outfit), 3))
    for ax, item in zip(axes, outfit):
        ax.imshow(item.image)
        ax.set_title(item.category, fontsize=8)
        ax.axis('off')

    plt.suptitle(f"Compatibility Score: {pred_score:.4f}", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(output_img_path, bbox_inches='tight')
    plt.show()
    print(f"Outfit image with score saved to: {output_img_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test outfit compatibility by index.")
    parser.add_argument('--index', type=int, required=True, help="Index of the outfit in test.json")
    args = parser.parse_args()
    main(args.index)
