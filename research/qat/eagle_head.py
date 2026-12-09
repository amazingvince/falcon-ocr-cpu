"""EAGLE draft head and checkpoint loading."""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from research.qat import pack_draft_head

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "draft-head" / "train"))
from eagle3 import DIM, FFN, HEADS, HEAD_DIM, KV_HEADS, LAYERS, DraftHead, q8_prefix_row, rope  # noqa: E402


def pool_visual_tokens_exact(img_feats: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Deterministic disjoint-bin 1D average pooling along raster reading order."""
    n, c = img_feats.shape
    if n <= max_tokens or max_tokens <= 0:
        return img_feats
    m = max_tokens
    starts = [(i * n) // m for i in range(m)]
    ends = [((i + 1) * n) // m for i in range(m)]
    counts = torch.tensor([e - s for s, e in zip(starts, ends)], device=img_feats.device, dtype=torch.long)
    bin_ids = torch.repeat_interleave(torch.arange(m, device=img_feats.device, dtype=torch.long), counts)
    out = torch.zeros((m, c), device=img_feats.device, dtype=torch.float32)
    out.index_add_(0, bin_ids, img_feats.float())
    out.div_(counts.float().unsqueeze(-1).clamp_min(1.0))
    return out.to(img_feats.dtype)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=torch.finfo(torch.float32).eps).to(x.dtype)


class EagleBlock(nn.Module):
    """One EAGLE-3 decoder block (first block takes `[emb, hidden]`; deeper blocks take `hidden`)."""

    def __init__(self, first_block: bool, vis_xattn: bool):
        super().__init__()
        self.first_block = first_block
        self.vis_xattn = vis_xattn
        in_qkv = 2 * DIM if first_block else DIM
        self.qkv = nn.Linear(in_qkv, (HEADS + 2 * KV_HEADS) * HEAD_DIM, bias=False)
        self.o = nn.Linear(HEADS * HEAD_DIM, DIM, bias=False)
        if vis_xattn:
            self.q2 = nn.Linear(DIM, HEADS * HEAD_DIM, bias=False)
            self.o2 = nn.Linear(HEADS * HEAD_DIM, DIM, bias=False)
        self.w13 = nn.Linear(DIM, 2 * FFN, bias=False)
        self.w2 = nn.Linear(FFN, DIM, bias=False)
        with torch.no_grad():
            self.o.weight.mul_(0.1)
            self.w2.weight.mul_(0.1)
            if vis_xattn:
                self.o2.weight.mul_(0.02)

    def qkv_proj(self, hidden: torch.Tensor, tok_emb: torch.Tensor | None, pos: torch.Tensor):
        if self.first_block:
            assert tok_emb is not None
            a = torch.cat([_rms(tok_emb), _rms(hidden)], dim=-1)
        else:
            a = _rms(hidden)
        qkv = self.qkv(a).view(a.shape[0], HEADS + 2 * KV_HEADS, HEAD_DIM)
        q = qkv[:, :HEADS]
        k = qkv[:, HEADS : HEADS + KV_HEADS]
        v = qkv[:, HEADS + KV_HEADS :]
        q = rope(_rms(q), pos)
        k = rope(_rms(k), pos)
        return q, k, v

    @staticmethod
    def attend(
        q: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        mask: torch.Tensor | None,
        is_causal: bool = False,
    ):
        if is_causal and mask is None:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k_all.transpose(0, 1)[None],
                v_all.transpose(0, 1)[None],
                is_causal=True,
                enable_gqa=True,
            )
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k_all.transpose(0, 1)[None],
                v_all.transpose(0, 1)[None],
                attn_mask=mask[None, None] if mask is not None else None,
                enable_gqa=True,
            )
        return out[0].transpose(0, 1).reshape(q.shape[0], HEADS * HEAD_DIM)

    def finish(self, hidden: torch.Tensor, attn_out: torch.Tensor, vis_kv: tuple[torch.Tensor, torch.Tensor] | None):
        h = hidden + self.o(attn_out)
        if self.vis_xattn and vis_kv is not None:
            q2 = _rms(self.q2(_rms(h)).view(-1, HEADS, HEAD_DIM))
            k2, v2 = vis_kv
            xout = F.scaled_dot_product_attention(
                q2.transpose(0, 1)[None],
                k2.transpose(0, 1)[None],
                v2.transpose(0, 1)[None],
                enable_gqa=True,
            )
            h = h + self.o2(xout[0].transpose(0, 1).reshape(-1, HEADS * HEAD_DIM))
        g = self.w13(_rms(h)).view(-1, FFN, 2)
        h = h + self.w2(F.relu(g[..., 0]).square() * g[..., 1])
        return h


class EagleLabHead(nn.Module):
    """Composable EAGLE-3 draft head supporting 1..N layers, 3..4 feature layers, and pooled visual KV."""

    def __init__(
        self,
        vocab_ids: torch.Tensor,
        embedding: torch.Tensor,
        target_head: torch.Tensor,
        final_norm: torch.Tensor,
        *,
        feature_layers: tuple[int, ...] = (2, 11, 19),
        num_layers: int = 1,
        vis_mode: str = "none",
        vis_tokens: int = 128,
        draft_window: int = 0,
    ):
        super().__init__()
        if vis_mode not in ("none", "prefix", "xattn"):
            raise ValueError(f"unsupported vis_mode: {vis_mode}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if draft_window < 0:
            raise ValueError("draft_window must be >= 0")
        self.feature_layers = tuple(feature_layers)
        self.num_layers = num_layers
        self.vis_mode = vis_mode
        self.vis_tokens = vis_tokens if vis_mode != "none" else 0
        self.draft_window = int(draft_window)
        self.register_buffer("vocab_ids", vocab_ids.long(), persistent=True)
        self.embedding = nn.Embedding.from_pretrained(embedding.float(), freeze=True)
        self.fc = nn.Linear(len(self.feature_layers) * DIM, DIM, bias=False)
        if vis_mode != "none":
            self.vis_kv = nn.Linear(DIM, 2 * KV_HEADS * HEAD_DIM, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.vis_kv.weight, mean=0.0, std=0.02)
        else:
            self.vis_kv = None
        self.blocks = nn.ModuleList(
            [EagleBlock(first_block=(i == 0), vis_xattn=(vis_mode == "xattn" and i == 0)) for i in range(num_layers)]
        )
        self.norm = nn.RMSNorm(DIM, eps=1e-5)
        self.head = nn.Linear(DIM, len(vocab_ids), bias=False)
        with torch.no_grad():
            self.head.weight.copy_(target_head[vocab_ids].float())
            self.norm.weight.copy_(final_norm.float())

    def fuse(self, feats: torch.Tensor) -> torch.Tensor:
        n_feat = len(self.feature_layers)
        parts = feats.view(*feats.shape[:-1], n_feat, DIM)
        return self.fc(_rms(parts).flatten(-2))

    def compute_vis_kv(self, img_feats: torch.Tensor | None, *, q8_prefix: bool) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.vis_mode == "none" or self.vis_kv is None or img_feats is None or img_feats.shape[0] == 0:
            return None
        pooled = pool_visual_tokens_exact(img_feats, self.vis_tokens)
        vis_h = self.fuse(pooled)
        kv = self.vis_kv(_rms(vis_h)).view(-1, 2, KV_HEADS, HEAD_DIM)
        k_vis = _rms(kv[:, 0])
        v_vis = kv[:, 1]
        if q8_prefix:
            k_vis, v_vis = q8_prefix_row(k_vis), q8_prefix_row(v_vis)
        return k_vis, v_vis

    @torch.no_grad()
    def warm_start_from_v1(self, init_state: dict[str, torch.Tensor], target_layers=None, source_layers=()):
        """Warm-start cleanly from a trained v1 or v2 draft safetensors dict."""
        load_backbone_weights(self, init_state, target_layers, source_layers)
        if "head.weight" in init_state:
            self.head.weight.copy_(init_state["head.weight"].float())
        elif "head_down.weight" in init_state:
            w = init_state["head_up.weight"].float() @ init_state["head_down.weight"].float()
            self.head.weight.copy_(w)


@torch.no_grad()
def load_backbone_weights(draft: EagleLabHead, state: dict[str, torch.Tensor], target_layers, source_layers):
    src_fc = state["fc.weight"]
    weight = draft.fc.weight
    if src_fc.shape[1] > weight.shape[1]:
        raise ValueError(f"cannot warm-start fc {weight.shape} from {src_fc.shape}")
    if src_fc.shape[1] < weight.shape[1]:
        nn.init.normal_(weight, mean=0.0, std=0.01)
    if not source_layers:
        weight[:, :src_fc.shape[1]].copy_(src_fc)
    else:
        blocks = dict(zip(source_layers, src_fc.split(DIM, dim=1), strict=True))
        for layer, dst in zip(draft.feature_layers, weight.split(DIM, dim=1), strict=True):
            if layer in blocks:
                dst.copy_(blocks[layer])

    for idx, block in enumerate(draft.blocks):
        prefix = "" if idx == 0 and "blocks.0.qkv.weight" not in state else f"blocks.{idx}."
        if idx == 0 or f"{prefix}qkv.weight" in state:
            for name in ("qkv", "o", "w13", "w2"):
                getattr(block, name).weight.copy_(state[f"{prefix}{name}.weight"].float())
        elif target_layers is not None:
            tl = target_layers[str(min(20, 19 + idx))]
            block.qkv.weight.copy_(tl.attention.wqkv.weight.float())
            block.o.weight.copy_(tl.attention.wo.weight.float() * 0.05)
            block.w13.weight.copy_(tl.feed_forward.w13.weight.float())
            block.w2.weight.copy_(tl.feed_forward.w2.weight.float() * 0.05)
        else:
            block.o.weight.mul_(0.05)
            block.w2.weight.mul_(0.05)

    if draft.vis_kv is not None and "vis_kv.weight" in state:
        draft.vis_kv.weight.copy_(state["vis_kv.weight"].float())
    b0 = draft.blocks[0]
    if b0.vis_xattn and "blocks.0.q2.weight" in state and "blocks.0.o2.weight" in state:
        b0.q2.weight.copy_(state["blocks.0.q2.weight"].float())
        b0.o2.weight.copy_(state["blocks.0.o2.weight"].float())
    draft.norm.weight.copy_(state["norm.weight"].float())


def load_eagle_head(init_path, student, feature_layers, num_layers, vis_mode, vis_tokens, draft_window):
    with safe_open(str(init_path), framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
        source_layers = tuple(int(x) for x in (f.metadata() or {}).get("layers", "").split(",") if x.strip())
    output = student.model.output.weight.detach()
    vocab_ids = state["vocab_ids"].long().to(output.device)
    draft = EagleLabHead(
        vocab_ids,
        student.model.tok_embeddings.weight.detach(),
        output,
        student.model.norm.weight.detach(),
        feature_layers=feature_layers,
        num_layers=num_layers,
        vis_mode=vis_mode,
        vis_tokens=vis_tokens,
        draft_window=draft_window,
    ).to(output.device)
    draft.warm_start_from_v1(state, target_layers=student.model.layers, source_layers=source_layers)
    return draft


def export_draft_safetensors(
    draft: DraftHead | EagleLabHead,
    out_path: pathlib.Path,
    extra_meta: dict[str, str],
    *,
    pack_w4: bool,
    lab_metadata: bool = False,
):
    stacked = isinstance(draft, EagleLabHead)
    layers = draft.feature_layers if stacked else LAYERS
    is_v1 = not stacked or (draft.num_layers == 1 and layers == LAYERS and draft.vis_mode == "none")
    state = {
        name: tensor.detach().cpu().to(torch.int32 if name == "vocab_ids" else torch.float32).contiguous()
        for name, tensor in draft.state_dict().items()
        if name != "embedding.weight"
    }
    if is_v1:
        if stacked:
            for name in ("qkv", "o", "w13", "w2"):
                state[f"{name}.weight"] = state.pop(f"blocks.0.{name}.weight")
        else:
            names = ("fc", "qkv", "o", "w13", "w2", "norm")
            tensors = {f"{name}.weight": state[f"{name}.weight"] for name in names}
            tensors["vocab_ids"] = state["vocab_ids"]
            if "head.0.weight" in state:
                tensors["head_down.weight"] = state["head.0.weight"]
                tensors["head_up.weight"] = state["head.1.weight"]
            else:
                tensors["head.weight"] = state["head.weight"]
            state = tensors

    meta = {
        "format": "falcon-ocr-draft-head-v1" if is_v1 else "falcon-ocr-draft-head-v2",
        "layers": ",".join(map(str, layers)),
        "dim": str(DIM),
        "heads": str(HEADS),
        "kv_heads": str(KV_HEADS),
        "head_dim": str(HEAD_DIM),
        "ffn": str(FFN),
        "rope_theta": "10000",
        "norm_eps": "1e-5",
        "draft_vocab": str(len(state["vocab_ids"])),
        "image": "false",
    }
    if stacked:
        w4_bytes_est = sum(
            (t.numel() * 0.5625) if (k.endswith(".weight") and t.ndim == 2 and t.shape[1] % 32 == 0) else (t.numel() * 4)
            for k, t in state.items()
        )
        meta.update({
            "num_layers": str(draft.num_layers),
            "vis_mode": draft.vis_mode,
            "vis_tokens": str(draft.vis_tokens),
            "image": "false" if draft.vis_mode == "none" else "pooled",
            "trainable_params": str(sum(t.numel() for k, t in state.items() if k != "vocab_ids")),
            "est_w4_mb": f"{w4_bytes_est / (1024 * 1024):.2f}",
        })
        if not lab_metadata:
            meta["draft_window"] = str(draft.draft_window)
        if lab_metadata or not is_v1:
            meta["n_feat_layers"] = str(len(layers))
        sink_tokens = int(getattr(draft, "draft_sink_tokens", 0))
        if sink_tokens > 0:
            meta["draft_sink_tokens"] = str(sink_tokens)
    else:
        meta["acceptance_metric"] = "verified_teacher_forced_prefix_full_vocab_w4_draft_q8_kv"
    meta.update(extra_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial")
    save_file(state, str(tmp), metadata=meta)
    tmp.replace(out_path)

    if pack_w4 and stacked and draft.num_layers == 1 and draft.vis_mode == "none":
        w4_path = out_path.with_name(f"{out_path.stem}-w4{out_path.suffix}")
        pack_draft_head.pack(out_path, w4_path)
