from torch import nn 
from typing import List, Tuple, Union
from ..data.datatypes import FashionItem, FashionCompatibilityQuery
from dataclasses import dataclass
from .modules.encoder import CLIPItemEncoder
from .outfit_transformer import OutfitTransformer, OutfitTransformerConfig
import numpy as np
import torch


#class for outfit transformer
#use fashionclip
@dataclass
class OutfitCLIPTransformerConfig(OutfitTransformerConfig):
    item_enc_clip_model_name: str = "patrickjohncyh/fashion-clip"
    num_categories: int = 11

class OutfitCLIPTransformer(OutfitTransformer):

    def __init__(
        self, 
        cfg: OutfitCLIPTransformerConfig = OutfitCLIPTransformerConfig()
    ):
        super().__init__(cfg)

        self.d_embed = self.item_enc.d_embed

        # Learnable category embeddings
        self.category_embeddings = nn.Parameter(
            torch.randn(cfg.num_categories, self.d_embed) * 0.02
        )

        # Subspace projectors
        self.n_subspaces = 16
        self.subspace_projectors = nn.Parameter(
            torch.randn(self.n_subspaces, self.d_embed) * 0.02
        )

        # Category to index mapping (Polyvore semantic categories)
        self.category_to_idx = {
            'tops': 0,
            'bottoms': 1,
            'shoes': 2,
            'outerwear': 3,
            'all-body': 4,
            'accessories': 5,
            'bags': 6,
            'jewellery': 7,
            'eyewear': 8,
            'hats': 9,
            'scarves': 10
        }
        self.idx_lookup = {v: k for k, v in self.category_to_idx.items()}

    def _init_item_enc(self) -> CLIPItemEncoder:
        """Builds the outfit encoder using configuration parameters."""
        self.item_enc = CLIPItemEncoder(
            model_name=self.cfg.item_enc_clip_model_name,
            enc_norm_out=self.cfg.item_enc_norm_out,
            aggregation_method=self.cfg.aggregation_method
        )

    def apply_category_positional_embedding(self, outfits: List[List[FashionItem]], item_embs: torch.Tensor) -> torch.Tensor:
        B, L, D = item_embs.shape
        category_ids = torch.zeros((B, L), dtype=torch.long, device=item_embs.device)
        max_len = max(len(o) for o in outfits)

        all_categories = [[self.category_to_idx.get(item.category, 0) for item in outfit] for outfit in outfits]
        padded = torch.tensor([c + [0]*(L - len(c)) if len(c) < L else c[:L] for c in all_categories], device=item_embs.device)

        category_embs = self.category_embeddings[padded]  # (B, L, D)
        return item_embs + category_embs

    def predict_score(self, query: List[FashionCompatibilityQuery], use_precomputed_embedding: bool = False) -> torch.Tensor:
        outfits = [q.outfit for q in query]

        if use_precomputed_embedding:
            assert all([item.embedding is not None for item in sum(outfits, [])])
            item_embs = [[item.embedding for item in outfit] for outfit in outfits]
            item_embs, mask = self._pad_and_mask_for_embs(item_embs)
        else:
            images, texts, mask = self._pad_and_mask_for_outfits(outfits)
            item_embs = self.item_enc(images, texts)

        # Add category embedding as positional analogue
        item_embs = self.apply_category_positional_embedding(outfits, item_embs)

        # === Subspace Projection Logic ===
        B, L, D = item_embs.shape
        N = self.n_subspaces

        expanded_inputs = item_embs.unsqueeze(2) * self.subspace_projectors.view(1, 1, N, D)
        projected = expanded_inputs.view(B * N, L, D)

        expanded_mask = mask.unsqueeze(1).expand(-1, N, -1).reshape(B * N, L)
        encoded = self._style_enc_forward(projected, src_key_padding_mask=expanded_mask)
        encoded = encoded.view(B, N, L, D)

        outfit_emb = encoded.mean(dim=2).mean(dim=1)
        scores = self.predict_ffn(outfit_emb)
        return scores

    def precompute_clip_embedding(self, item: List[FashionItem]) -> np.ndarray:
        """Precomputes the encoder(backbone) embeddings for a list of fashion items."""
        outfits = [[item_] for item_ in item]
        images, texts, mask = self._pad_and_mask_for_outfits(outfits)
        enc_outs = self.item_enc(images, texts) # [B, 1, D]
        embeddings = enc_outs[:, 0, :] # [B, D]
        return embeddings.detach().cpu().numpy()
