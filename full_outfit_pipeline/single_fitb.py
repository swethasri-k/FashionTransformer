import json
import torch
import pickle
import matplotlib.pyplot as plt
import argparse
import os

from transformers.utils.dummy_pt_objects import Qwen2ForQuestionAnswering

from ..data.datasets.polyvore import load_metadata, load_item
from ..models.load import load_model
from ..data.datatypes import FashionItem, FashionComplementaryQuery
#setu
def main(index):
    json_path = '/content/outfit-transformer/datasets/polyvore/nondisjoint/fill_in_the_blank/test.json'
    dataset_dir = '/content/outfit-transformer/datasets/polyvore'
    embedding_pkl_path = '/content/outfit-transformer/datasets/polyvore_0.pkl'
    checkpoint_path = '/content/outfit-transformer/checkpoints/NonDisjoint/Complementary/epoch_160.pth'
    output_img_path = f"/content/fitb_result_{index}.jpg"
    with open(json_path, 'r') as f:
        fitb_data = json.load(f)

    data_point = fitb_data[index]

    meta_data = load_metadata(dataset_dir)

    with open(embedding_pkl_path, 'rb') as f:
        e_data = pickle.load(f)
    embedding_dict = {}
    for i in range(len(e_data['ids'])):
        item_id = e_data['ids'][i]
        emb = e_data['embeddings'][i]
        embedding_dict[item_id] = emb

    # Load query outfit
    outfit_items = []
    for item_id in data_point["question"]:
        item = load_item(dataset_dir, meta_data, item_id, load_image=True, embedding_dict=embedding_dict)
        outfit_items.append(item)


    # Load candidates
    candidates = []
    for item_id in data_point['answers']:
        item = load_item(dataset_dir, meta_data, item_id, load_image=True, embedding_dict=embedding_dict)
        candidates.append(item)

    correct_label = data_point["label"]
    blank_position = data_point["blank_position"]
    category = candidates[correct_label].category

    # Build query
    question  = [FashionComplementaryQuery(outfit=outfit_items, category=category)]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(model_type='clip', checkpoint=checkpoint_path)
    model.eval().to(device)

    # Run inference
    with torch.no_grad():
        query_emb = model(question, use_precomputed_embedding=True).unsqueeze(1)  # [1, 1, D]
        cand_embs = model(candidates, use_precomputed_embedding=True).view(1, 4, -1)  # [1, 4, D]
        distances = torch.norm(query_emb - cand_embs, dim=-1)  # [1, 4]
        prediction = torch.argmin(distances, dim=-1).item()

    print(f"[Prediction] Selected: {prediction}")

    # Visualization
    n = len(outfit_items) + 1
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))

    for i, item in enumerate(outfit_items):
        axes[i].imshow(item.image)
        axes[i].set_title(item.category, fontsize=8)
        axes[i].axis('off')

    # Predicted item
    pred_img = candidates[prediction].image
    axes[-1].imshow(pred_img)
    axes[-1].set_title(f"Predicted\n({candidates[prediction].category})", fontsize=9)
    axes[-1].axis('off')

    plt.suptitle(f"for blank_postion:{blank_position} the FITB Prediction label : {prediction}", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(output_img_path, bbox_inches='tight')
    plt.show()
    print(f"[Saved] Visualization saved to: {output_img_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single FITB test by index")
    parser.add_argument('--index', type=int, required=True, help="Index of FITB sample")
    args = parser.parse_args()
    main(args.index)
