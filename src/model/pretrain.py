import torch
import torch.nn as nn

from .skateformer import SkateFormerEncoder
from .losses import (
    SubCenterArcFace,
    MultiPositiveMoCo,
    TextAlignmentHead,
)


class SLRPretrainModel(nn.Module):
    """
    Unified non-episodic pretraining model:
    SkateFormer + Sub-Center ArcFace + Multi-Positive MoCo + Text Alignment.
    """

    def __init__(
        self,
        num_classes: int = 2731,
        emb_dim: int = 256,
        text_dim: int = 768,
        phon_cardinalities: list[int] | None = None,
        queue_size: int = 8192,
        w_arcface: float = 1.0,
        w_moco: float = 0.5,
        w_text: float = 0.5,
        num_subcenters: int = 2,
    ):
        super().__init__()
        self.encoder = SkateFormerEncoder(emb_dim=emb_dim)
        self.moco = MultiPositiveMoCo(
            self.encoder, emb_dim=emb_dim, queue_size=queue_size
        )
        self.arcface = SubCenterArcFace(
            emb_dim=emb_dim,
            num_classes=num_classes,
            num_subcenters=num_subcenters,
        )
        self.text_head = TextAlignmentHead(emb_dim=emb_dim, text_dim=text_dim)

        # phon_cardinalities is retained for call-site compatibility and ignored.
        self.w_arcface = w_arcface
        self.w_moco = w_moco
        self.w_text = w_text

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """O(1) inference clip encoding -> L2-normalized (B, emb_dim)."""
        return self.encoder(x)

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        labels: torch.Tensor,
        text_emb: torch.Tensor | None = None,
        phon_targets: torch.Tensor | None = None,
        mp_adj: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        q_emb, loss_moco = self.moco(x_q, x_k, labels, mp_adj=mp_adj)
        loss_arc = self.arcface(q_emb, labels)

        loss_text = (
            self.text_head(q_emb, text_emb, labels)
            if text_emb is not None
            else q_emb.new_tensor(0.0)
        )

        # phon_targets is accepted for call-site compatibility; no phonology loss.
        total = (
            self.w_arcface * loss_arc
            + self.w_moco * loss_moco
            + self.w_text * loss_text
        )
        return {
            "loss": total,
            "arcface": loss_arc.detach(),
            "moco": loss_moco.detach(),
            "text": loss_text.detach(),
            "q_emb": q_emb.detach(),
        }
