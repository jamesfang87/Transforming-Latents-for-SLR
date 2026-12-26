import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def build_prototype_bank(
    encoder: nn.Module,
    support_loader,
    num_classes: int,
    emb_dim: int,
    device: torch.device,
    desc: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encodes support clips into L2-normalized class prototypes (C, D)
    and returns (prototypes, all_keys, all_labels) for Tip-Adapter.
    """
    encoder.eval()
    proto_sum = torch.zeros(num_classes, emb_dim, device=device)
    proto_cnt = torch.zeros(num_classes, 1, device=device)
    all_keys, all_labels = [], []

    iterator = support_loader
    if desc is not None:
        iterator = tqdm(
            support_loader,
            desc=desc,
            total=len(support_loader),
            unit="batch",
            dynamic_ncols=True,
        )

    for batch in iterator:
        x = batch["x"].to(device)
        y = batch["label"].to(device)
        emb = encoder(x)

        proto_sum.index_add_(0, y, emb)
        proto_cnt.index_add_(0, y, torch.ones(y.size(0), 1, device=device))
        all_keys.append(emb)
        all_labels.append(y)

    prototypes = F.normalize(proto_sum / proto_cnt.clamp(min=1.0), p=2, dim=-1)
    return prototypes, torch.cat(all_keys, dim=0), torch.cat(all_labels, dim=0)


class TipAdapterClassifier(nn.Module):
    """
    O(C) inference using L2-normalized class prototypes + Tip-Adapter cache.
    """

    def __init__(
        self,
        prototypes: torch.Tensor,
        cache_keys: torch.Tensor | None = None,
        cache_labels: torch.Tensor | None = None,
        beta: float = 5.5,
        alpha: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("prototypes", F.normalize(prototypes, p=2, dim=-1))
        self.beta = beta
        self.alpha = alpha
        self.num_classes = prototypes.size(0)

        if cache_keys is not None and cache_labels is not None:
            self.register_buffer("cache_keys", F.normalize(cache_keys, p=2, dim=-1))
            self.register_buffer(
                "cache_vals", F.one_hot(cache_labels, self.num_classes).float()
            )
        else:
            self.cache_keys = None
            self.cache_vals = None

    @torch.no_grad()
    def forward(self, query_emb: torch.Tensor) -> torch.Tensor:
        """query_emb: (B, D) L2-normalized -> (B, C) class scores."""
        proto_logits = torch.matmul(query_emb, self.prototypes.T)
        if self.cache_keys is None:
            return proto_logits

        affinity = torch.matmul(query_emb, self.cache_keys.T)
        cache_logits = torch.exp(-self.beta * (1.0 - affinity)) @ self.cache_vals
        return proto_logits + self.alpha * cache_logits
