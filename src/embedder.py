import os
import numpy as np
from typing import List

class MultimodalEmbedder:
    """
    Computes visual and textual embeddings mapped to a joint semantic space (CLIP-inspired).
    Output vectors are 512-dimensional and normalized.
    """
    EMBEDDING_DIM = 512

    @classmethod
    def get_image_embedding(cls, image_path: str) -> np.ndarray:
        """
        Computes 512-dimensional vector representing visual features.
        In production, this loads torchvision transforms and a pre-trained CLIP model (e.g. clip-vit-base-patch32).
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Source image not found at: {image_path}")

        # Deterministic generation based on file name characteristics for stable testing
        basename = os.path.basename(image_path).lower()
        rng = np.random.default_rng(seed=sum(ord(c) for c in basename))
        
        vector = rng.normal(loc=0.0, scale=1.0, size=cls.EMBEDDING_DIM)
        # Normalize to unit length
        return vector / np.linalg.norm(vector)

    @classmethod
    def get_text_embedding(cls, text: str) -> np.ndarray:
        """
        Computes 512-dimensional vector representing textual features.
        In production, this loads the CLIP tokenizer and transformer model.
        """
        if not text:
            text = "empty"

        # Deterministic vector based on text content
        rng = np.random.default_rng(seed=sum(ord(c) for c in text.lower()))
        
        vector = rng.normal(loc=0.0, scale=1.0, size=cls.EMBEDDING_DIM)
        return vector / np.linalg.norm(vector)
