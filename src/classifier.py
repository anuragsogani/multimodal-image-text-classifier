import numpy as np
from typing import Dict, Any, List
from src.embedder import MultimodalEmbedder

class MultimodalClassifier:
    """
    Fuses visual and textual embeddings to categorize items into business taxonomies.
    Audits consistency across modalities to catch inventory description conflicts.
    """
    CATEGORIES = {
        "FOOTWEAR_RUNNING_SHOES": "running athletic shoes sneaker gym sport footwear",
        "APPAREL_JACKETS": "winter leather warm coat jacket outerwear apparel",
        "ACCESSORIES_WALLETS": "leather pocket purse credit wallet card accessories",
        "OFFENSE_EXPENSE_FOOD": "restaurant receipt lunch dinner meal food grocery expense"
    }

    def __init__(self):
        # Pre-compute textual category prototypes
        self.category_prototypes = {}
        for cat, keywords in self.CATEGORIES.items():
            emb = MultimodalEmbedder.get_text_embedding(keywords)
            self.category_prototypes[cat] = emb

    def classify_item(self, image_path: str, title: str) -> Dict[str, Any]:
        """
        Fuses modalities and returns target classification.
        1. Computes image and text embeddings.
        2. Measures cosine similarities against category prototypes.
        3. Identifies modality conflicts (e.g., image shows shoe, title says wallet).
        """
        img_emb = MultimodalEmbedder.get_image_embedding(image_path)
        text_emb = MultimodalEmbedder.get_text_embedding(title)

        # 1. Image Modality Classification
        img_scores = {cat: float(np.dot(img_emb, proto)) for cat, proto in self.category_prototypes.items()}
        best_img_cat = max(img_scores, key=img_scores.get)

        # 2. Text Modality Classification
        text_scores = {cat: float(np.dot(text_emb, proto)) for cat, proto in self.category_prototypes.items()}
        best_text_cat = max(text_scores, key=text_scores.get)

        # 3. Modality Fusion (Combined Average Cosine Similarity)
        fused_scores = {}
        for cat in self.CATEGORIES:
            fused_scores[cat] = round((img_scores[cat] + text_scores[cat]) / 2.0, 3)

        predicted_category = max(fused_scores, key=fused_scores.get)
        confidence = fused_scores[predicted_category]

        # 4. Consistency Audit
        is_consistent = best_img_cat == best_text_cat
        conflict_warning = ""
        if not is_consistent:
            conflict_warning = f"Alert: Modality conflict detected! Image resembles '{best_img_cat}', but text description resembles '{best_text_cat}'."

        return {
            "predicted_category": predicted_category,
            "confidence_score": confidence,
            "is_consistent": is_consistent,
            "conflict_warning": conflict_warning,
            "modality_scores": {
                "image_only_prediction": best_img_cat,
                "text_only_prediction": best_text_cat
            }
        }
