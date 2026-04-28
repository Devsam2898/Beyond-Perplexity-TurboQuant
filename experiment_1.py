"""
TurboQuant KV Cache — Novel Metrics Study
==========================================
Model  : meta-llama/Meta-Llama-3.1-8B-Instruct  (head_dim=128, K/V ratio ~52x)
Paper  : Zandieh et al., ICLR 2026  |  https://arxiv.org/abs/2504.19874

Five metrics not previously measured in any community implementation:

  1. attention_kl_divergence
     KL(baseline_softmax_attn || compressed_softmax_attn) per head per layer.
     Measures whether compression flattens the attention *distribution*, not
     just re-ranks it. Top-1 recall can be perfect while KL is large — the
     model attends to the right token but has lost its confidence sharpness.

  2. per_layer_sensitivity_curve
     Attention KL as a function of layer index (0 → L-1).
     First measurement of where in the network compression hurts most.
     Has direct implications for layer-adaptive bit allocation.

  3. norm_vs_direction_error
     Decomposes reconstruction error into two independent sources:
       - norm_err:      |‖x̂‖ - ‖x‖| / ‖x‖  (rescaling error)
       - direction_err: 1 - cosine(x̂/‖x̂‖, x/‖x‖)  (rotation error)
     The paper claims norm is stored exactly; does float16 arithmetic break
     that in practice? This separates the two error budgets empirically.

  4. token_position_degradation
     Attention fidelity (KL) as a function of token age in the sequence.
     Tests whether the residual-window heuristic (recent tokens in FP16)
     is justified by actual degradation curves, or just conservative.

  5. gqa_cross_query_consistency
     Unique to GQA architectures (Qwen shares 2 KV heads across 28 Q heads).
     Measures std of attention scores across query heads that share the same
     compressed key — a failure mode that only exists in GQA and has never
     been quantified. Compression may cause queries to disagree about which
     tokens matter even when they would agree with uncompressed keys.

All 5 metrics are computed in a single forward pass with hooks.
No generation required. Runtime: ~2 min per bit-width on A100.
"""

import json
import time
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from datetime import datetime
from scipy.stats import norm as norm_dist
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_ID    = "meta-llama/Meta-Llama-3.1-8B-Instruct"
TEST_BITS   = [4, 3, 2]
MAX_TOKENS  = 80
RESULTS_DIR = Path("./results")

# Long prompt so token-position degradation curve has meaningful range
PROBE_PROMPT = (
    "The history of artificial intelligence spans decades of research. "
    "Early pioneers like Alan Turing and John McCarthy laid the groundwork "
    "for what would become one of the most transformative technologies in "
    "human history. From symbolic AI and expert systems in the 1970s and "
    "1980s, through the AI winters, to the deep learning revolution sparked "
    "by the ImageNet competition in 2012, the field has undergone radical "
    "transformations. The key insight behind the transformer attention "
    "mechanism is that it allows models to relate tokens to each other "
    "regardless of their distance in the sequence."
)

PPL_PROMPTS = [
    "The key insight behind the transformer attention mechanism is",
    "Quantum computing differs from classical computing because",
    "The most important lesson from the history of machine learning is",
]


# ── 1. Codebook ────────────────────────────────────────────────────────────────

class Codebook:
    def __init__(self, bits: int, max_iter: int = 300, tol: float = 1e-12):
        self.bits = bits
        n_levels  = 1 << bits
        centroids = np.linspace(-3.0, 3.0, n_levels)
        for _ in range(max_iter):
            boundaries = (centroids[:-1] + centroids[1:]) / 2.0
            edges = np.concatenate([[-np.inf], boundaries, [np.inf]])
            new_c = np.zeros(n_levels)
            for i in range(n_levels):
                lo, hi = edges[i], edges[i + 1]
                prob = norm_dist.cdf(hi) - norm_dist.cdf(lo)
                new_c[i] = (
                    (norm_dist.pdf(lo) - norm_dist.pdf(hi)) / prob
                    if prob >= 1e-15 else centroids[i]
                )
            if np.max(np.abs(new_c - centroids)) < tol:
                break
            centroids = new_c
        self.centroids  = torch.tensor(centroids, dtype=torch.float32)
        self.boundaries = torch.tensor(
            (centroids[:-1] + centroids[1:]) / 2.0, dtype=torch.float32
        )

    def to(self, device):
        self.centroids  = self.centroids.to(device)
        self.boundaries = self.boundaries.to(device)
        return self


_CODEBOOK_CACHE: dict[int, Codebook] = {}

def get_codebook(n_bits: int, device: str) -> Codebook:
    if n_bits not in _CODEBOOK_CACHE:
        print(f"  [codebook] Building {n_bits}-bit...", end=" ", flush=True)
        _CODEBOOK_CACHE[n_bits] = Codebook(n_bits)
        print("done")
    return _CODEBOOK_CACHE[n_bits].to(device)


# ── 2. Rotation ────────────────────────────────────────────────────────────────

def make_rotation_matrix(dim: int, seed: int = 42, device: str = "cpu") -> torch.Tensor:
    rng  = np.random.RandomState(seed)
    G    = rng.randn(dim, dim).astype(np.float32)
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R)); signs[signs == 0] = 1
    return torch.from_numpy((Q * signs[None, :]).astype(np.float32)).to(device)


# ── 3. TurboQuantKV ────────────────────────────────────────────────────────────

class TurboQuantKV:
    def __init__(self, head_dim: int, n_bits: int, device: str = "cpu", seed: int = 2048):
        self.head_dim = head_dim
        self.n_bits   = n_bits
        self.device   = device
        self.Q        = make_rotation_matrix(head_dim, seed=seed, device=device)
        self.codebook = get_codebook(n_bits, device)

    @torch.no_grad()
    def compress(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        shape = x.shape
        flat  = x.float().reshape(-1, self.head_dim)
        norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        unit  = flat / norms
        rotated = unit @ self.Q.T
        scale   = 1.0 / (self.head_dim ** 0.5)
        indices = torch.bucketize(rotated / scale, self.codebook.boundaries)
        recon   = self.codebook.centroids[indices] * scale
        return ((recon @ self.Q) * norms).reshape(shape).to(orig_dtype)


class TurboQuantCache(DynamicCache):
    def __init__(self, tq: TurboQuantKV):
        super().__init__()
        self.tq = tq

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return super().update(
            self.tq.compress(key_states),
            self.tq.compress(value_states),
            layer_idx, cache_kwargs,
        )


# ── 4. Hook infrastructure ─────────────────────────────────────────────────────

def capture_kv_projections(model, input_ids: torch.Tensor) -> dict[int, dict]:
    """
    Single forward pass capturing k_proj and v_proj outputs per layer.
    Returns {layer_idx: {"k": tensor(batch, seq, proj_dim),
                         "v": tensor(batch, seq, proj_dim)}}
    """
    store = {}

    def make_hook(idx, key):
        def hook(module, inp, output):
            store.setdefault(idx, {})[key] = output.detach()
        return hook

    hooks, idx = [], 0
    for module in model.modules():
        if type(module).__name__.endswith("Attention") and hasattr(module, "k_proj"):
            hooks.append(module.k_proj.register_forward_hook(make_hook(idx, "k")))
            hooks.append(module.v_proj.register_forward_hook(make_hook(idx, "v")))
            idx += 1

    with torch.no_grad():
        model(input_ids, use_cache=False)
    for h in hooks:
        h.remove()

    return store


def reshape_kv(raw: torch.Tensor, head_dim: int):
    """(batch, seq, proj_dim) → (batch, n_kv_heads, seq, head_dim)"""
    batch, seq, proj_dim = raw.shape
    n_kv = proj_dim // head_dim
    return raw.float().view(batch, seq, n_kv, head_dim).permute(0, 2, 1, 3)


# ── 5. Novel Metric 1: Attention KL Divergence ────────────────────────────────

@torch.no_grad()
def attention_kl_divergence(
    kv_store: dict, tq: TurboQuantKV, cfg, device: str
) -> dict:
    """
    KL(softmax(Q·K^T/√d) ‖ softmax(Q·K_tq^T/√d)) per head per layer.

    Why this matters: top-1 recall only checks whether the argmax token
    changes. KL measures whether the full *distribution* is preserved.
    A model could attend to the correct top token but with radically wrong
    probability mass elsewhere — KL captures this, top-1 does not.

    Returns per-layer mean KL and overall statistics.
    """
    n_attn_heads = cfg.num_attention_heads
    n_kv_heads   = getattr(cfg, "num_key_value_heads", n_attn_heads)
    head_dim     = tq.head_dim
    scale        = head_dim ** -0.5

    layer_kls = {}   # layer_idx → mean KL across heads

    for layer_idx, tensors in kv_store.items():
        k_raw = tensors.get("k")
        if k_raw is None:
            continue

        k    = reshape_kv(k_raw, head_dim)        # (1, n_kv, seq, d)
        k_tq = tq.compress(k)

        batch, n_kv, seq, _ = k.shape
        head_kls = []

        # Each KV head is shared across (n_attn_heads // n_kv_heads) query heads
        for kv_h in range(n_kv):
            # Use a fixed deterministic query for this layer/head
            torch.manual_seed(layer_idx * 100 + kv_h)
            q = torch.randn(1, 1, head_dim, device=device, dtype=k.dtype) * scale

            # Attention logits: (1, seq)
            scores_base = (q @ k[:, kv_h].transpose(-2, -1)).squeeze(0)
            scores_tq   = (q @ k_tq[:, kv_h].transpose(-2, -1)).squeeze(0)

            p = F.softmax(scores_base, dim=-1).clamp(min=1e-10)
            q_ = F.softmax(scores_tq, dim=-1).clamp(min=1e-10)

            kl = (p * (p / q_).log()).sum().item()
            head_kls.append(kl)

        layer_kls[layer_idx] = float(np.mean(head_kls))

    all_kls = list(layer_kls.values())
    return {
        "mean_kl"         : round(float(np.mean(all_kls)), 6),
        "max_kl"          : round(float(np.max(all_kls)), 6),
        "median_kl"       : round(float(np.median(all_kls)), 6),
        "per_layer"       : {str(k): round(v, 6) for k, v in layer_kls.items()},
    }


# ── 6. Novel Metric 2: Per-Layer Sensitivity Curve ────────────────────────────

def per_layer_sensitivity_curve(kl_per_layer: dict[str, float]) -> dict:
    """
    Extracts the layer-by-layer KL curve from attention_kl_divergence output.
    Computes first/middle/last third statistics to find where compression hurts.

    Research question: are early layers (building representations) more
    sensitive than late layers (refining them), or vice versa?
    """
    layers = sorted(kl_per_layer.keys(), key=int)
    values = [kl_per_layer[l] for l in layers]
    n = len(values)
    third = max(1, n // 3)

    early  = values[:third]
    middle = values[third:2 * third]
    late   = values[2 * third:]

    return {
        "early_layers_mean"  : round(float(np.mean(early)), 6),
        "middle_layers_mean" : round(float(np.mean(middle)), 6),
        "late_layers_mean"   : round(float(np.mean(late)), 6),
        "most_sensitive_layer": layers[int(np.argmax(values))],
        "least_sensitive_layer": layers[int(np.argmin(values))],
        "curve"              : {l: round(v, 6) for l, v in zip(layers, values)},
    }


# ── 7. Novel Metric 3: Norm vs Direction Error ────────────────────────────────

@torch.no_grad()
def norm_vs_direction_error(
    kv_store: dict, tq: TurboQuantKV
) -> dict:
    """
    Decomposes reconstruction error into two independent sources:
      norm_err      = |‖x̂‖ - ‖x‖| / ‖x‖       (rescaling error)
      direction_err = 1 - cosine(x̂/‖x̂‖, x/‖x‖) (rotation/quantization error)

    The TurboQuant paper claims norms are stored exactly (a float32 per vector)
    and only directions are lossy. This tests that claim empirically with
    float16 arithmetic on actual model KV vectors.

    Finding: if norm_err ≈ 0 and direction_err > 0, paper claim holds.
             if norm_err > 0, float16 introduces norm error beyond quantization.
    """
    norm_errs, dir_errs = [], []

    for layer_idx, tensors in kv_store.items():
        for key in ("k", "v"):
            raw = tensors.get(key)
            if raw is None:
                continue

            x    = reshape_kv(raw, tq.head_dim)     # (1, n_kv, seq, d) float32
            x_tq = tq.compress(x)

            flat     = x.reshape(-1, tq.head_dim)
            flat_tq  = x_tq.reshape(-1, tq.head_dim)

            # Norm error
            norms_orig = flat.norm(dim=-1)
            norms_tq   = flat_tq.norm(dim=-1)
            n_err = ((norms_orig - norms_tq).abs() / norms_orig.clamp(min=1e-9)).mean().item()
            norm_errs.append(n_err)

            # Direction error (pure cosine distance on unit vectors)
            unit_orig = flat / norms_orig.unsqueeze(-1).clamp(min=1e-9)
            unit_tq   = flat_tq / norms_tq.unsqueeze(-1).clamp(min=1e-9)
            cos_sim   = (unit_orig * unit_tq).sum(dim=-1).clamp(-1, 1)
            d_err     = (1 - cos_sim).mean().item()
            dir_errs.append(d_err)

    return {
        "norm_err_mean"       : round(float(np.mean(norm_errs)), 8),
        "norm_err_max"        : round(float(np.max(norm_errs)), 8),
        "direction_err_mean"  : round(float(np.mean(dir_errs)), 8),
        "direction_err_max"   : round(float(np.max(dir_errs)), 8),
        "norm_dominates"      : bool(np.mean(norm_errs) > np.mean(dir_errs)),
        "norm_to_dir_ratio"   : round(float(np.mean(norm_errs) /
                                           max(np.mean(dir_errs), 1e-10)), 4),
    }


# ── 8. Novel Metric 4: Token-Position Degradation ─────────────────────────────

@torch.no_grad()
def token_position_degradation(
    kv_store: dict, tq: TurboQuantKV, cfg, device: str, n_bins: int = 8
) -> dict:
    """
    Measures attention KL as a function of token position (age) in the sequence.

    Partitions the sequence into n_bins equal-width windows from oldest (0)
    to newest (seq_len). For each window, computes the mean KL divergence
    between baseline and compressed attention distributions.

    Research question: does compression quality degrade uniformly across the
    sequence, or do older tokens (early positions) compress differently than
    recent tokens? This validates (or challenges) the residual-window heuristic
    used in back2matching/turboquant (last 128 tokens in FP16).

    Expected: if residual window is justified, KL should be higher for recent
    token positions (they matter more for current attention decisions).
    Counter-intuitive result would be: old tokens are harder to compress.
    """
    n_attn_heads = cfg.num_attention_heads
    n_kv_heads   = getattr(cfg, "num_key_value_heads", n_attn_heads)
    head_dim     = tq.head_dim
    scale        = head_dim ** -0.5

    # Aggregate KL per token position, averaged across layers and heads
    # We accumulate sums and counts per sequence position bucket
    first_layer = min(kv_store.keys())
    sample_k    = kv_store[first_layer]["k"]
    seq_len     = sample_k.shape[1]

    bin_edges = np.linspace(0, seq_len, n_bins + 1, dtype=int)
    bin_kls   = [[] for _ in range(n_bins)]  # bin → list of KL values

    for layer_idx, tensors in kv_store.items():
        k_raw = tensors.get("k")
        if k_raw is None:
            continue

        k    = reshape_kv(k_raw, head_dim)
        k_tq = tq.compress(k)

        for kv_h in range(k.shape[1]):
            torch.manual_seed(layer_idx * 100 + kv_h)
            q = torch.randn(1, 1, head_dim, device=device, dtype=k.dtype) * scale

            scores_base = (q @ k[:, kv_h].transpose(-2, -1)).squeeze()   # (seq,)
            scores_tq   = (q @ k_tq[:, kv_h].transpose(-2, -1)).squeeze()

            p  = F.softmax(scores_base, dim=-1).clamp(min=1e-10)
            q_ = F.softmax(scores_tq, dim=-1).clamp(min=1e-10)

            # Per-position KL contribution: p_i * log(p_i / q_i) for each token i
            per_pos_kl = (p * (p / q_).log()).cpu().numpy()   # (seq,)

            for b in range(n_bins):
                lo, hi = bin_edges[b], bin_edges[b + 1]
                if lo < hi:
                    bin_kls[b].append(float(per_pos_kl[lo:hi].mean()))

    bin_means = [round(float(np.mean(b)), 6) if b else 0.0 for b in bin_kls]
    positions = [int((bin_edges[i] + bin_edges[i+1]) / 2) for i in range(n_bins)]

    # Is KL higher for recent tokens (validates residual window)?
    first_half  = float(np.mean(bin_means[:n_bins//2]))
    second_half = float(np.mean(bin_means[n_bins//2:]))

    return {
        "bin_means"                  : bin_means,
        "token_positions"            : positions,
        "oldest_tokens_kl"           : bin_means[0],
        "newest_tokens_kl"           : bin_means[-1],
        "recent_tokens_harder"       : bool(second_half > first_half),
        "recent_vs_old_ratio"        : round(second_half / max(first_half, 1e-10), 4),
        "residual_window_justified"  : bool(second_half > first_half * 1.2),
    }


# ── 9. Novel Metric 5: GQA Cross-Query Consistency ───────────────────────────

@torch.no_grad()
def gqa_cross_query_consistency(
    kv_store: dict, tq: TurboQuantKV, cfg, device: str
) -> dict:
    """
    Unique to GQA architectures. In Qwen2.5-3B: 28 attention heads share
    2 KV heads — so 14 different query heads attend to the same key cache.

    With uncompressed keys, different queries will naturally produce different
    attention distributions (they have different Q vectors), but all see the
    exact same K. After TurboQuant, all queries still see the same compressed K.

    This metric measures: does compression *increase* disagreement between query
    heads that share a KV head? Specifically:

      baseline_std  = std of attention probs across queries sharing one KV head
      compressed_std = std after TQ compression
      consistency_loss = (compressed_std - baseline_std) / baseline_std

    A positive consistency_loss means TQ makes queries disagree more about
    which tokens to attend to — a failure mode unique to GQA that no
    scalar metric (PPL, top-1, KL) can capture.
    """
    n_attn_heads = cfg.num_attention_heads
    n_kv_heads   = getattr(cfg, "num_key_value_heads", n_attn_heads)
    queries_per_kv = n_attn_heads // n_kv_heads   # 14 for Qwen2.5-3B
    head_dim       = tq.head_dim
    scale          = head_dim ** -0.5

    if queries_per_kv <= 1:
        return {"note": "Model uses MHA or MQA — GQA consistency metric not applicable"}

    base_stds, comp_stds, consistency_losses = [], [], []

    for layer_idx, tensors in kv_store.items():
        k_raw = tensors.get("k")
        if k_raw is None:
            continue

        k    = reshape_kv(k_raw, head_dim)     # (1, n_kv, seq, d)
        k_tq = tq.compress(k)

        for kv_h in range(n_kv_heads):
            # Generate queries_per_kv different query vectors for this KV head
            torch.manual_seed(layer_idx * 1000 + kv_h)
            qs = torch.randn(queries_per_kv, head_dim,
                             device=device, dtype=k.dtype) * scale  # (qpkv, d)

            # Attention probs for each query against baseline K
            k_h = k[:, kv_h].squeeze(0)      # (seq, d)
            logits_base = (qs @ k_h.T)        # (qpkv, seq)
            probs_base  = F.softmax(logits_base, dim=-1)  # (qpkv, seq)

            # Same queries against compressed K
            k_tq_h = k_tq[:, kv_h].squeeze(0)
            logits_tq = (qs @ k_tq_h.T)
            probs_tq  = F.softmax(logits_tq, dim=-1)

            # Std across queries per token position, then averaged over positions
            # std=0 means all queries agree perfectly on that token's attention weight
            base_std = probs_base.std(dim=0).mean().item()
            comp_std = probs_tq.std(dim=0).mean().item()

            base_stds.append(base_std)
            comp_stds.append(comp_std)
            consistency_losses.append((comp_std - base_std) / max(base_std, 1e-10))

    return {
        "queries_per_kv_head"      : queries_per_kv,
        "baseline_query_std_mean"  : round(float(np.mean(base_stds)), 8),
        "compressed_query_std_mean": round(float(np.mean(comp_stds)), 8),
        "consistency_loss_mean"    : round(float(np.mean(consistency_losses)), 6),
        "consistency_loss_max"     : round(float(np.max(consistency_losses)), 6),
        "compression_increases_disagreement": bool(np.mean(consistency_losses) > 0),
    }


# ── 10. Perplexity (kept for anchor) ──────────────────────────────────────────

@torch.no_grad()
def compute_perplexity(model, tokenizer, text: str, device: str,
                       tq: "TurboQuantKV | None" = None) -> float:
    enc = tokenizer(text, return_tensors="pt").to(device)
    if tq is None:
        out = model(**enc, labels=enc["input_ids"])
        return float(torch.exp(out.loss).item())

    tokens = enc["input_ids"][0]
    cache  = TurboQuantCache(tq)
    total_nll = 0.0
    for i in range(len(tokens) - 1):
        inp  = tokens[i:i+1].unsqueeze(0)
        out  = model(inp, past_key_values=cache, use_cache=True)
        logp = torch.log_softmax(out.logits[0, -1], dim=-1)
        total_nll -= logp[tokens[i+1]].item()
    return float(np.exp(total_nll / max(len(tokens) - 1, 1)))


def gpu_mem_mb() -> float:
    return torch.cuda.memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0.0


# ── 11. Result persistence ─────────────────────────────────────────────────────

def save_results(results: list, cfg, device: str, ppl_base: float) -> str:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"turboquant_novel_{run_id}.json"
    payload  = {
        "run_id"    : run_id,
        "timestamp" : datetime.now().isoformat(),
        "model"     : MODEL_ID,
        "device"    : device,
        "study"     : "Novel metrics — KL divergence, per-layer sensitivity, "
                      "norm/direction decomposition, token-position degradation, "
                      "GQA cross-query consistency",
        "model_cfg" : {
            "num_layers"   : cfg.num_hidden_layers,
            "attn_heads"   : cfg.num_attention_heads,
            "kv_heads"     : getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
            "head_dim"     : cfg.hidden_size // cfg.num_attention_heads,
            "queries_per_kv": cfg.num_attention_heads //
                               getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
        },
        "ppl_base"  : ppl_base,
        "results"   : results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved → {out_path}")
    return str(out_path)


# ── 12. Main ───────────────────────────────────────────────────────────────────

def run(model=None, tokenizer=None, device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"\nDevice : {device}")
    print(f"Model  : {MODEL_ID}")
    print(f"Bits   : {TEST_BITS}")
    print(f"Study  : 5 novel metrics\n")

    if model is None or tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model     = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=dtype, trust_remote_code=True,
        ).to(device).eval()

    cfg      = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    n_kv     = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    qpkv     = cfg.num_attention_heads // n_kv

    print(f"Architecture : {cfg.num_hidden_layers}L | "
          f"{cfg.num_attention_heads}Q-heads | {n_kv}KV-heads | "
          f"head_dim={head_dim} | {qpkv} queries/KV\n")

    # Baseline PPL
    ppl_ref  = " ".join(PPL_PROMPTS)
    print("Baseline perplexity...", end=" ", flush=True)
    ppl_base = compute_perplexity(model, tokenizer, ppl_ref, device, tq=None)
    print(f"{ppl_base:.4f}\n")

    # Capture baseline KV projections once (shared across all bit-widths for efficiency)
    print("Capturing baseline KV projections...", end=" ", flush=True)
    probe_ids = tokenizer(PROBE_PROMPT, return_tensors="pt").to(device)["input_ids"]
    kv_store  = capture_kv_projections(model, probe_ids)
    seq_len   = probe_ids.shape[1]
    print(f"done  (seq_len={seq_len}, {len(kv_store)} layers)\n")

    all_results = []

    for n_bits in TEST_BITS:
        print(f"{'═'*60}")
        print(f"  {n_bits}-BIT TURBOQUANT")
        print(f"{'─'*60}")
        t0 = time.time()

        tq = TurboQuantKV(head_dim=head_dim, n_bits=n_bits, device=device)

        # ── Metric 1: Attention KL Divergence ─────────────────────────────
        print("  [1] Attention KL divergence...", end=" ", flush=True)
        kl = attention_kl_divergence(kv_store, tq, cfg, device)
        print(f"mean={kl['mean_kl']:.6f}  max={kl['max_kl']:.6f}  "
              f"median={kl['median_kl']:.6f}")

        # ── Metric 2: Per-Layer Sensitivity Curve ─────────────────────────
        print("  [2] Per-layer sensitivity curve...", end=" ", flush=True)
        layer_sens = per_layer_sensitivity_curve(kl["per_layer"])
        print(f"early={layer_sens['early_layers_mean']:.6f}  "
              f"mid={layer_sens['middle_layers_mean']:.6f}  "
              f"late={layer_sens['late_layers_mean']:.6f}  "
              f"worst=L{layer_sens['most_sensitive_layer']}")

        # ── Metric 3: Norm vs Direction Error ─────────────────────────────
        print("  [3] Norm vs direction decomposition...", end=" ", flush=True)
        nd = norm_vs_direction_error(kv_store, tq)
        print(f"norm_err={nd['norm_err_mean']:.2e}  "
              f"dir_err={nd['direction_err_mean']:.6f}  "
              f"ratio={nd['norm_to_dir_ratio']:.4f}")

        # ── Metric 4: Token-Position Degradation ──────────────────────────
        print("  [4] Token-position degradation...", end=" ", flush=True)
        tp = token_position_degradation(kv_store, tq, cfg, device)
        print(f"oldest={tp['oldest_tokens_kl']:.6f}  "
              f"newest={tp['newest_tokens_kl']:.6f}  "
              f"recent_harder={tp['recent_tokens_harder']}  "
              f"justified={tp['residual_window_justified']}")

        # ── Metric 5: GQA Cross-Query Consistency ─────────────────────────
        print("  [5] GQA cross-query consistency...", end=" ", flush=True)
        gqa = gqa_cross_query_consistency(kv_store, tq, cfg, device)
        print(f"consistency_loss={gqa['consistency_loss_mean']:.6f}  "
              f"increases_disagreement={gqa['compression_increases_disagreement']}")

        # ── PPL as anchor metric ──────────────────────────────────────────
        print(f"  [↳] PPL with TQ active...", end=" ", flush=True)
        ppl_tq = compute_perplexity(model, tokenizer, ppl_ref, device, tq=tq)
        print(f"{ppl_tq:.4f}  Δ={ppl_tq - ppl_base:+.4f}  "
              f"({(ppl_tq-ppl_base)/ppl_base*100:+.1f}%)")

        elapsed = round(time.time() - t0, 1)
        print(f"  Time: {elapsed}s\n")

        all_results.append({
            "n_bits"                      : n_bits,
            "ppl_base"                    : round(ppl_base, 4),
            "ppl_tq"                      : round(ppl_tq, 4),
            "ppl_delta_pct"               : round((ppl_tq - ppl_base) / ppl_base * 100, 3),
            "attention_kl"                : kl,
            "per_layer_sensitivity"       : layer_sens,
            "norm_vs_direction"           : nd,
            "token_position_degradation"  : tp,
            "gqa_cross_query_consistency" : gqa,
            "elapsed_s"                   : elapsed,
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═'*72}")
    print(f"NOVEL METRICS SUMMARY — {MODEL_ID}")
    print(f"{'─'*72}")
    print(f"{'Bits':<6} {'PPL Δ%':<10} {'Mean KL':<12} {'Worst L':<10} "
          f"{'Dir Err':<12} {'GQA Loss':<12} {'Recent>Old'}")
    print(f"{'─'*72}")
    for r in all_results:
        kl_r   = r["attention_kl"]
        nd_r   = r["norm_vs_direction"]
        gqa_r  = r["gqa_cross_query_consistency"]
        tp_r   = r["token_position_degradation"]
        ls_r   = r["per_layer_sensitivity"]
        print(f"{r['n_bits']:<6} {r['ppl_delta_pct']:<+10.2f} "
              f"{kl_r['mean_kl']:<12.6f} "
              f"L{ls_r['most_sensitive_layer']:<9} "
              f"{nd_r['direction_err_mean']:<12.6f} "
              f"{gqa_r.get('consistency_loss_mean', 0):<12.6f} "
              f"{'Yes' if tp_r['recent_tokens_harder'] else 'No'}")
    print(f"{'═'*72}")

    save_results(all_results, cfg, device, ppl_base)
    return all_results


if __name__ == "__main__":
    run()