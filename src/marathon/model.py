"""Nano-class reference model and optimizers for Marathon.

A decoder-only transformer (RoPE, RMSNorm, QK-norm, SwiGLU, PyTorch SDPA) and
Muon for hidden matrices with AdamW for embeddings, head and norms. The
official parent checkpoints were trained with exactly this code (`nano`
preset, arch_v2=True).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 257
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    arch_v2: bool = False

    @classmethod
    def from_preset(
        cls, preset: str, vocab_size: int = 257, block_size: int = 256, arch_v2: bool = False
    ) -> "GPTConfig":
        presets = {
            "tiny": dict(n_layer=4, n_head=4, n_embd=192),       # ~2.0M params (fast unit/CI)
            "nano": dict(n_layer=6, n_head=6, n_embd=384),       # ~10.7M params (1 GPU / MPS)
            "small": dict(n_layer=12, n_head=12, n_embd=768),    # ~88M params (1-8x H100)
            "medium": dict(n_layer=24, n_head=16, n_embd=1024),  # ~308M params (8x H100 flagship)
            "large": dict(n_layer=28, n_head=16, n_embd=1280),   # ~557M params (8x H100 scaling)
        }
        if preset not in presets:
            raise ValueError(f"Unknown model preset '{preset}'. Choose from {list(presets)}")
        return cls(vocab_size=vocab_size, block_size=block_size, arch_v2=arch_v2, **presets[preset])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(dim: int, max_seq_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, has_v_res: bool = False) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.v_lambda = nn.Parameter(torch.tensor(0.5)) if has_v_res else None

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v_out = v
        if self.v_lambda is not None and v0 is not None:
            vl = self.v_lambda.to(dtype=v.dtype)
            v = (1.0 - vl) * v + vl * v0
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C)), v_out


class SwiGLU(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = int(((dim * 8) // 3 + 63) // 64 * 64)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg, has_v_res=(cfg.arch_v2 and layer_idx > 0))
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg.n_embd)
        if cfg.arch_v2:
            self.resid_lambda = nn.Parameter(torch.tensor(1.0))
            self.x0_lambda = nn.Parameter(torch.tensor(0.1))
        else:
            self.resid_lambda = None
            self.x0_lambda = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.resid_lambda is not None and self.x0_lambda is not None and x0 is not None:
            x = self.resid_lambda.to(dtype=x.dtype) * x + self.x0_lambda.to(dtype=x.dtype) * x0
        attn_out, v_out = self.attn(self.ln1(x), cos, sin, v0=v0)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, v_out


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.ln_0 = RMSNorm(cfg.n_embd) if cfg.arch_v2 else None
        self.blocks = nn.ModuleList([TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = precompute_rope(cfg.n_embd // cfg.n_head, cfg.block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        if cfg.arch_v2:
            for block in self.blocks:
                nn.init.zeros_(block.attn.proj.weight)
                nn.init.zeros_(block.mlp.w3.weight)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.tok_emb(idx)
        x0 = self.ln_0(x) if self.ln_0 is not None else None
        if x0 is not None:
            x = x0
        v0: torch.Tensor | None = None
        for i, block in enumerate(self.blocks):
            x, v_out = block(x, self.rope_cos, self.rope_sin, x0=x0, v0=v0)
            if i == 0 and self.cfg.arch_v2:
                v0 = v_out
        logits = self.lm_head(self.ln_f(x))
        if self.cfg.arch_v2:
            logits = 30.0 * torch.tanh(logits / 30.0)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LoRALinear(nn.Module):
    """Low-Rank Adapter wrapping a frozen nn.Linear layer (delta W = (alpha / rank) * B @ A)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        for p in self.base.parameters():
            p.requires_grad_(False)
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_a = self.lora_a.to(dtype=x.dtype)
        lora_b = self.lora_b.to(dtype=x.dtype)
        return out + F.linear(F.linear(x, lora_a), lora_b) * self.scaling


def inject_lora(model: GPT, rank: int = 16, alpha: float = 32.0) -> int:
    """Freeze all base weights and wrap attention/MLP projections with LoRALinear adapters.

    Called AFTER Phase 0 (Base Era training or `--init-base-ckpt` loading) so base checkpoints
    remain 100% compatible and initial anchor-1 predictions match the base model bit-for-bit.
    Returns the number of trainable LoRA parameters.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        if isinstance(block.attn.qkv, nn.Linear):
            block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank, alpha=alpha)  # type: ignore[assignment]
        if isinstance(block.attn.proj, nn.Linear):
            block.attn.proj = LoRALinear(block.attn.proj, rank=rank, alpha=alpha)  # type: ignore[assignment]
        if isinstance(block.mlp.w12, nn.Linear):
            block.mlp.w12 = LoRALinear(block.mlp.w12, rank=rank, alpha=alpha)  # type: ignore[assignment]
        if isinstance(block.mlp.w3, nn.Linear):
            block.mlp.w3 = LoRALinear(block.mlp.w3, rank=rank, alpha=alpha)  # type: ignore[assignment]
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 3. Built-in Muon Optimizer (Newton-Schulz Orthogonalized Momentum, à la modded-nanogpt)
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, bf16: bool = False) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration to orthogonalize 2D gradient updates."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if (bf16 and G.is_cuda) else G.float()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D Transformer hidden matrices (paired with AdamW for embeddings/norms)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        bf16_ns: bool = False,
        weight_decay: float = 0.0,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                bf16_ns=bf16_ns,
                weight_decay=weight_decay,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            bf16_ns = group["bf16_ns"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                buf = state.setdefault("momentum_buffer", torch.zeros_like(g))
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                if update.ndim == 2:
                    update = zeropower_via_newtonschulz5(update, steps=ns_steps, bf16=bf16_ns)
                    scale = max(1.0, update.size(0) / update.size(1)) ** 0.5
                    p.add_(update, alpha=-lr * scale)
                else:
                    p.add_(update, alpha=-lr)
        return None


def build_optimizers(
    model: GPT, opt_name: str, lr: float, bf16_ns: bool = False, muon_wd: float = 0.0
) -> list[torch.optim.Optimizer]:
    """Build either pure AdamW or Muon (2D hidden matrices) + AdamW (embeddings & norms)."""
    if opt_name == "adamw":
        trainable = [p for p in model.parameters() if p.requires_grad]
        return [torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)] if trainable else []
    if opt_name == "muon":
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        opts: list[torch.optim.Optimizer] = []
        if muon_params:
            opts.append(Muon(muon_params, lr=lr * 10.0, momentum=0.95, bf16_ns=bf16_ns, weight_decay=muon_wd))
        if adam_params:
            opts.append(torch.optim.AdamW(adam_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05))
        return opts
    raise ValueError(f"Unknown optimizer '{opt_name}'. Choose 'adamw' or 'muon'.")
