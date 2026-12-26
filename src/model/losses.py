import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """ArcFace with K=3 sub-centers per class to absorb noisy/occluded clips."""

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        num_subcenters: int = 2,
        scale: float = 30.0,
        margin: float = 0.35,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.K = num_subcenters
        self.scale = scale
        self.margin = margin
        self.label_smoothing = label_smoothing

        self.weight = nn.Parameter(torch.empty(num_classes * num_subcenters, emb_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def cosine_scores(self, emb: torch.Tensor) -> torch.Tensor:
        """Returns max-over-subcenters cosine similarity per class."""
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        cos_all = F.linear(emb, w_norm).view(-1, self.num_classes, self.K)
        cosine, _ = cos_all.max(dim=-1)
        return cosine

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = self.cosine_scores(emb)
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)


class MultiPositiveMoCo(nn.Module):
    """Momentum Contrast with multi-positive class matching and minimal-pair hard-negative margin."""

    def __init__(
        self,
        encoder: nn.Module,
        emb_dim: int = 512,
        queue_size: int = 8192,
        momentum: float = 0.999,
        temperature: float = 0.07,
        mp_margin: float = 0.10,
    ):
        super().__init__()
        self.encoder_q = encoder
        self.encoder_k = copy.deepcopy(encoder)
        for p in self.encoder_k.parameters():
            p.requires_grad = False

        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.mp_margin = mp_margin

        self.register_buffer(
            "queue_emb", F.normalize(torch.randn(queue_size, emb_dim), dim=-1)
        )
        self.register_buffer(
            "queue_labels", torch.full((queue_size,), -1, dtype=torch.long)
        )
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for p_q, p_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            p_k.data.mul_(self.momentum).add_(p_q.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor, labels: torch.Tensor):
        B = keys.size(0)
        ptr = int(self.queue_ptr.item())
        if ptr + B <= self.queue_size:
            self.queue_emb[ptr : ptr + B] = keys
            self.queue_labels[ptr : ptr + B] = labels
        else:
            rem = self.queue_size - ptr
            self.queue_emb[ptr:] = keys[:rem]
            self.queue_labels[ptr:] = labels[:rem]
            self.queue_emb[: B - rem] = keys[rem:]
            self.queue_labels[: B - rem] = labels[rem:]
        self.queue_ptr[0] = (ptr + B) % self.queue_size

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        labels: torch.Tensor,
        mp_adj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.encoder_q(x_q)

        with torch.no_grad():
            self._momentum_update()
            k = self.encoder_k(x_k)

        all_k = torch.cat([k, self.queue_emb.clone().detach()], dim=0)
        all_labels = torch.cat([labels, self.queue_labels.clone().detach()], dim=0)

        sim = torch.matmul(q, all_k.T)
        valid_mask = all_labels.unsqueeze(0) >= 0
        pos_mask = (labels.unsqueeze(1) == all_labels.unsqueeze(0)) & valid_mask

        if mp_adj is not None:
            safe_labels = all_labels.clamp(min=0)
            mp_mask = mp_adj[labels][:, safe_labels] & valid_mask & (~pos_mask)
            sim = sim + mp_mask.float() * self.mp_margin

        logits = (sim / self.temperature).masked_fill(~valid_mask, -1e4)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_count = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(log_prob * pos_mask.float()).sum(dim=1) / pos_count

        self._dequeue_and_enqueue(k, labels)
        return q, loss.mean()


class TextAlignmentHead(nn.Module):
    """Multi-positive contrastive alignment between skeleton embeddings and frozen caption embeddings."""

    def __init__(self, emb_dim: int, text_dim: int = 768):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, text_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(
        self, vis_emb: torch.Tensor, text_emb: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        v = F.normalize(self.proj(vis_emb), p=2, dim=-1)
        t = F.normalize(text_emb, p=2, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)

        logits_v2t = torch.matmul(v, t.T) * scale
        logits_t2v = logits_v2t.T

        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        pos_dist = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        loss_v2t = -(pos_dist * F.log_softmax(logits_v2t, dim=1)).sum(dim=1).mean()
        loss_t2v = -(pos_dist * F.log_softmax(logits_t2v, dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_v2t + loss_t2v)

