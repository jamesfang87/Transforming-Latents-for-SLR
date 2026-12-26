import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth: drops entire residual branches per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class SkateMSA(nn.Module):
    """
    Skeletal-Temporal Multi-Head Self-Attention (Skate-MSA).
    Splits channels into 4 equal groups, one for each Skate-Type partition:
      Type 1: Neighboring joints (L) x Local motion (M)
      Type 2: Distant joints (N)     x Local motion (M)
      Type 3: Neighboring joints (L) x Strided/Global motion (K)
      Type 4: Distant joints (N)     x Strided/Global motion (K)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        attn_drop: float = 0.5,
        proj_drop: float = 0.1,
    ):
        super().__init__()
        assert (
            dim % 4 == 0 and num_heads % 4 == 0
        ), "dim and num_heads must be divisible by 4."
        self.dim = dim
        self.num_heads = num_heads
        self.heads_per_type = num_heads // 4
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _attend(self, qkv_chunk: torch.Tensor) -> torch.Tensor:
        """
        qkv_chunk: (B, num_win, win_tokens, 3 * C_g)
        returns:   (B, num_win, win_tokens, C_g)
        """
        B, W, S, _ = qkv_chunk.shape
        qkv = qkv_chunk.reshape(B * W, S, 3, self.heads_per_type, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each: (B*W, H_g, S, D_h)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        # Use explicit attention rather than fused SDPA kernels. On sm75 GPUs
        # (RTX 2060), the CUTLASS memory-efficient backward kernel has been
        # unstable with dropout and can intermittently produce illegal memory
        # access errors when kernels execute asynchronously.
        scale = self.head_dim**-0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        if self.training and self.attn_drop > 0.0:
            attn = F.dropout(attn, p=self.attn_drop, training=True)
        out = torch.matmul(attn, v)
        return out.transpose(1, 2).reshape(B, W, S, self.heads_per_type * self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        M: int,
        K: int,
        N: int,
        L: int,
    ) -> torch.Tensor:
        """
        x: (B, T, V, C) where T = K * M and V = N * L.
        """
        B, T, V, C = x.shape
        qkv = self.qkv(x)  # (B, T, V, 3C)
        # Split into 4 Skate-Type chunks of (B, T, V, 3 * C // 4)
        c1, c2, c3, c4 = qkv.chunk(4, dim=-1)
        C_g = C // 4

        # Reshape into (B, K, M, N, L, 3*C_g)
        # Type 1: window=(K, N), tokens=(M, L)
        t1 = (
            c1.view(B, K, M, N, L, 3 * C_g)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, K * N, M * L, 3 * C_g)
        )
        o1 = (
            self._attend(t1)
            .view(B, K, N, M, L, C_g)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, T, V, C_g)
        )

        # Type 2: window=(K, L), tokens=(M, N)
        t2 = (
            c2.view(B, K, M, N, L, 3 * C_g)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(B, K * L, M * N, 3 * C_g)
        )
        o2 = (
            self._attend(t2)
            .view(B, K, L, M, N, C_g)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(B, T, V, C_g)
        )

        # Type 3: window=(M, N), tokens=(K, L)
        t3 = (
            c3.view(B, K, M, N, L, 3 * C_g)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(B, M * N, K * L, 3 * C_g)
        )
        o3 = (
            self._attend(t3)
            .view(B, M, N, K, L, C_g)
            .permute(0, 3, 1, 2, 4, 5)
            .reshape(B, T, V, C_g)
        )

        # Type 4: window=(M, L), tokens=(K, N)
        t4 = (
            c4.view(B, K, M, N, L, 3 * C_g)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, M * L, K * N, 3 * C_g)
        )
        o4 = (
            self._attend(t4)
            .view(B, M, L, K, N, C_g)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, T, V, C_g)
        )

        out = torch.cat([o1, o2, o3, o4], dim=-1)  # (B, T, V, C)
        return self.proj_drop(self.proj(out))


class SkateFormerBlock(nn.Module):
    """Pre-LN SkateFormer block: Depthwise T-Conv + Skate-MSA + FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        kernel_size: int = 7,
        drop: float = 0.1,
        attn_drop: float = 0.5,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Depthwise temporal convolution for local motion continuity
        self.t_conv = nn.Conv2d(
            dim,
            dim,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0),
            groups=dim,
        )
        self.attn = SkateMSA(
            dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, M: int, K: int, N: int, L: int) -> torch.Tensor:
        h = self.norm1(x)
        # Local temporal conv branch
        h_conv = self.t_conv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x + self.drop_path(h_conv + self.attn(h, M=M, K=K, N=N, L=L))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class TemporalDownsample(nn.Module):
    """Halves temporal length T -> T // 2 while expanding channels."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_dim, out_dim, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0)
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.norm(x)


class SkateFormerEncoder(nn.Module):
    """
    SkateFormer backbone for (B, 64, 59, 4) skeleton tensors -> L2-normalized (B, emb_dim).
    Uses only the 2D position (x, y) and confidence, ignoring depth. Appends
    confidence-masked velocity (dx, dy) -> 5 input channels per joint.
    Internally pads V=59 -> 60 (N=5, L=12) for exact Skate-Type partitioning.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        dims: tuple[int, int, int] = (96, 192, 192),
        depths: tuple[int, int, int] = (2, 2, 2),
        num_heads: int = 8,
        num_frames: int = 64,
        num_joints: int = 59,
        drop: float = 0.1,
        attn_drop: float = 0.5,
        drop_path_rate: float = 0.2,
        head_drop: float = 0.0,
    ):
        super().__init__()
        self.num_joints = num_joints
        # Pad V=59 -> 60 so V_pad = N * L = 5 * 12
        self.N, self.L = 5, 12
        self.v_pad = self.N * self.L
        self.pad_v = self.v_pad - num_joints
        assert self.pad_v >= 0

        # Input channels: (x, y, conf, dx, dy) = 5
        self.stem = nn.Sequential(
            nn.Linear(5, dims[0]),
            nn.LayerNorm(dims[0]),
            nn.GELU(),
        )
        self.joint_embed = nn.Parameter(torch.randn(1, 1, self.v_pad, dims[0]) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, num_frames, 1, dims[0]) * 0.02)

        # Stage 1: T=64 (K=8, M=8) -> Stage 2: T=32 (K=4, M=8) -> Stage 3: T=16 (K=4, M=4)
        self.stage_mk = [(8, 8), (8, 4), (4, 4)]

        # Linear stochastic-depth schedule over all encoder blocks.
        total_depth = sum(depths)
        dpr = [
            drop_path_rate * i / max(total_depth - 1, 1) for i in range(total_depth)
        ]
        idx = 0
        stage_dprs = []
        for depth in depths:
            stage_dprs.append(dpr[idx : idx + depth])
            idx += depth

        self.stage1 = nn.ModuleList(
            [
                SkateFormerBlock(
                    dims[0],
                    num_heads,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=stage_dprs[0][i],
                )
                for i in range(depths[0])
            ]
        )
        self.down1 = TemporalDownsample(dims[0], dims[1])

        self.stage2 = nn.ModuleList(
            [
                SkateFormerBlock(
                    dims[1],
                    num_heads,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=stage_dprs[1][i],
                )
                for i in range(depths[1])
            ]
        )
        self.down2 = TemporalDownsample(dims[1], dims[2])

        self.stage3 = nn.ModuleList(
            [
                SkateFormerBlock(
                    dims[2],
                    num_heads,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=stage_dprs[2][i],
                )
                for i in range(depths[2])
            ]
        )

        self.norm_out = nn.LayerNorm(dims[2])
        self.pool_score = nn.Linear(dims[2], 1)
        self.head_drop = nn.Dropout(head_drop) if head_drop > 0.0 else nn.Identity()
        self.head = nn.Linear(dims[2], emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 64, 59, 4) float32 with (x, y, depth, confidence); depth is ignored.
        returns: (B, emb_dim) L2-normalized embedding
        """
        coords = x[..., :2]
        conf = x[..., 3:4]
        valid = (conf.squeeze(-1) > 0.0) & (coords.abs().sum(dim=-1) > 0.0)

        vel = torch.zeros_like(coords)
        both_valid = (valid[:, 1:] & valid[:, :-1]).unsqueeze(-1).float()
        vel[:, 1:] = (coords[:, 1:] - coords[:, :-1]) * both_valid

        feat = torch.cat([coords, conf, vel], dim=-1)  # (B, T, 59, 5)
        if self.pad_v > 0:
            feat = F.pad(feat, (0, 0, 0, self.pad_v))  # (B, T, 60, 5)

        h = self.stem(feat) + self.joint_embed + self.time_embed[:, : feat.size(1)]

        for blk in self.stage1:
            h = blk(h, M=self.stage_mk[0][0], K=self.stage_mk[0][1], N=self.N, L=self.L)
        h = self.down1(h)

        for blk in self.stage2:
            h = blk(h, M=self.stage_mk[1][0], K=self.stage_mk[1][1], N=self.N, L=self.L)
        h = self.down2(h)

        for blk in self.stage3:
            h = blk(h, M=self.stage_mk[2][0], K=self.stage_mk[2][1], N=self.N, L=self.L)

        # Drop padded dummy joint before attention pooling
        h = self.norm_out(h[:, :, : self.num_joints, :])  # (B, T/4, 59, C)
        B, T_out, V, C = h.shape
        tokens = h.reshape(B, T_out * V, C)
        weights = F.softmax(self.pool_score(tokens), dim=1)
        pooled = (tokens * weights).sum(dim=1)
        return F.normalize(self.head(self.head_drop(pooled)), p=2, dim=-1)
