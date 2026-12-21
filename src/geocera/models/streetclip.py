"""StreetCLIP cosine scoring with the frozen checkpoint normalization."""

import numpy as np

from .preprocess import PreprocessSpec, prepare_image


class StreetCLIP:
    def __init__(self, models, cfg, labels):
        from transformers import CLIPModel, CLIPProcessor

        self.torch = models.torch
        self.model = models.frozen("streetclip", CLIPModel)
        processor = models.processor("streetclip", CLIPProcessor)
        pre = processor.image_processor
        self.spec = PreprocessSpec(tuple(cfg["preprocess"]["streetclip"]),
                                   tuple(pre.image_mean), tuple(pre.image_std))
        if [row["class_id"] for row in labels] != list(range(cfg["class_count"])):
            raise ValueError("StreetCLIP requires the complete ordered label map")
        prompt = cfg["evidence"]["country_prompt"]
        tokens = processor.tokenizer([prompt.format(country=row["prompt_country"]) for row in labels],
                                     padding=True, truncation=False, return_tensors="pt").to("cuda")
        if tokens.input_ids.shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError("A StreetCLIP country prompt exceeds the token limit")
        with self.torch.inference_mode():
            self.text = self._unit(self.model.get_text_features(**tokens))

    def _unit(self, features):
        lengths = self.torch.linalg.vector_norm(features, dim=-1, keepdim=True)
        if not self.torch.isfinite(features).all() or not self.torch.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("StreetCLIP returned invalid embeddings")
        return features / lengths

    def __call__(self, images):
        tensor = self.torch.from_numpy(np.stack([prepare_image(rgb, self.spec) for rgb in images])).to("cuda")
        with self.torch.inference_mode():
            values = (self._unit(self.model.get_image_features(pixel_values=tensor)) @ self.text.T).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("StreetCLIP returned nonfinite cosine scores")
        return values
