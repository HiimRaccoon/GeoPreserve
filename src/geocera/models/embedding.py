"""DINOv3 CLS and deterministic, class-level similarity mining."""

import numpy as np

from .preprocess import PreprocessSpec, prepare_image


def unit_vectors(values):
    array = np.asarray(values)
    lengths = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Nonfinite or zero-norm model embedding")
    return array / lengths


def rank_prototypes(vectors, top_count, weak_gap):
    ids = sorted(vectors)
    prototypes = np.stack([
        unit_vectors(unit_vectors(np.asarray(vectors[c], dtype=np.float64)).mean(axis=0))
        for c in ids
    ])
    cosines = prototypes @ prototypes.T
    records = []
    for i, label in enumerate(ids):
        other = sorted((j for j in range(len(ids)) if j != i),
                       key=lambda j: (-cosines[i, j], ids[j]))[:top_count]
        if len(other) < 2:
            raise ValueError("Confuser mining requires at least three classes")
        top = [{"class_id": ids[j], "cosine": float(cosines[i, j])} for j in other]
        confuser = top[0]["class_id"]
        gap = top[0]["cosine"] - top[1]["cosine"]
        reasons = [reason for condition, reason in [
            (len(vectors[label]) == 1, "target_single_train"),
            (len(vectors[confuser]) == 1, "confuser_single_train"),
            (gap < weak_gap, "small_cosine_gap"),
        ] if condition]
        records.append({"class_id": label, "top": top, "confuser_id": confuser,
                        "gap": gap, "weak_flag": bool(reasons), "weak_reasons": reasons,
                        "n_train": len(vectors[label])})
    return prototypes, records


class DinoEmbedder:
    def __init__(self, models, scientific):
        from transformers import AutoModel

        self.torch = models.torch
        self.model = models.frozen("dinov3", AutoModel)
        cfg = scientific["preprocess"]
        self.spec = PreprocessSpec(tuple(cfg["dinov3"]), tuple(cfg["imagenet_mean"]), tuple(cfg["imagenet_std"]))

    def __call__(self, images):
        inputs = np.stack([prepare_image(rgb, self.spec) for rgb in images])
        with self.torch.inference_mode():
            values = self.model(pixel_values=self.torch.from_numpy(inputs).to("cuda")).last_hidden_state[:, 0]
        result = values.cpu().numpy()
        if result.shape != (len(images), 768):
            raise ValueError("Unexpected DINOv3 CLS shape")
        unit_vectors(result)
        return result
