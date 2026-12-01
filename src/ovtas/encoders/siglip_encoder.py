"""
SigLIP encoder backend.

SigLIP (Zhai et al., 2023) replaces CLIP's softmax InfoNCE loss with
an independent sigmoid binary loss per image-text pair, removing the
need for a global normalization across the batch. The paper's
empirical study (Table III) finds SigLIP to be the strongest VLM
family for zero-shot TAS on average, making it the recommended default
backbone for this codebase.

Like ``clip_encoder.py``, this module is the only place that imports
``torch`` / ``transformers``. Install the optional dependencies with:

    pip install -e ".[vlm]"

Recommended checkpoint for limited hardware: ``google/siglip-base
-patch16-224`` (~203M parameters), the default below.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ovtas.encoders.base import BaseVLMEncoder, _l2_normalize_rows, resolve_torch_device
from ovtas.encoders.registry import ENCODERS


@ENCODERS.register("siglip")
class SiglipEncoder(BaseVLMEncoder):
    """Google SigLIP vision-language dual encoder via HuggingFace.

    Parameters
    ----------
    model_name:
        HuggingFace model id, e.g. ``"google/siglip-base-patch16-224"``
        or ``"google/siglip-so400m-patch16-256-i18n"``.
    device:
        ``"cpu"``, ``"cuda"``, or ``"mps"``. Defaults to best available GPU.
    batch_size:
        Batch size used internally when encoding many images at once.
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        device: str = None,
        batch_size: int = 16,
    ):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:  # pragma: no cover - exercised only w/o extras
            raise ImportError(
                "SiglipEncoder requires the optional 'vlm' extra. Install it with:\n"
                "    pip install -e \".[vlm]\"\n"
                "(This pulls in torch, transformers, and Pillow.)"
            ) from exc

        self._torch = torch
        self.name = f"siglip-{model_name.replace('/', '_')}"
        self.device = resolve_torch_device(device)
        self.batch_size = batch_size

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        # FRAGILITY NOTE: text_config and vision_config should have the same
        # hidden_size for SigLIP, but this is not guaranteed for all checkpoints.
        # Revisit if ever switching to an asymmetric SigLIP variant.
        self._embed_dim = self.model.config.text_config.hidden_size

        # SigLIP parameterizes its sigmoid loss as sigma(scale * cos + bias);
        # both are learned and must be reapplied at inference.
        self.logit_scale = float(self.model.logit_scale.exp().detach().cpu())
        self.logit_bias = float(self.model.logit_bias.detach().cpu())

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def encode_images(self, images: Sequence) -> np.ndarray:
        torch = self._torch
        all_feats = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                inputs = self.processor(images=list(batch), return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(**inputs)
                # get_image_features() returns BaseModelOutputWithPooling in
                # this transformers version; the embedding tensor is .pooler_output.
                all_feats.append(feats.pooler_output.cpu().numpy())
        if not all_feats:
            return np.zeros((0, self._embed_dim))
        return _l2_normalize_rows(np.concatenate(all_feats, axis=0))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            inputs = self.processor(
                text=list(texts), return_tensors="pt", padding="max_length"
            ).to(self.device)
            feats = self.model.get_text_features(**inputs)
        # get_text_features() returns BaseModelOutputWithPooling in this
        # transformers version; the embedding tensor is .pooler_output.
        return _l2_normalize_rows(feats.pooler_output.cpu().numpy())
