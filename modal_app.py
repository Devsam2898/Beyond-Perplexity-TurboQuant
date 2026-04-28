"""
TurboQuant Novel Metrics — Modal Deployment (Modal 1.0+ compatible)
====================================================================
Run   :  modal run modal_app.py
         modal run modal_app.py --bits 4
         modal run modal_app.py --bits 4,3,2

Before running, create the HF secret once:
  modal secret create huggingface HF_TOKEN=hf_your_token_here

Model requires HuggingFace access approval:
  https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct
"""

import json
import modal
from pathlib import Path

# ── Volumes ───────────────────────────────────────────────────────────────────
model_volume   = modal.Volume.from_name("turboquant-models",  create_if_missing=True)
results_volume = modal.Volume.from_name("turboquant-results", create_if_missing=True)

MODEL_ID    = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL_DIR   = "/models/llama-3.1-8b-instruct"
RESULTS_DIR = "/results"

# ── Image ─────────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "torchaudio",
    )
    .pip_install(
        "transformers>=4.43.0",
        "huggingface_hub",
        "accelerate",
        "scipy",
        "numpy",
        "sentencepiece",
        "tiktoken",
        "protobuf",
    )
    .add_local_file("experiment_1.py", "/root/experiment_1.py")
)

app = modal.App("turboquant-novel-metrics", image=image)


# ── Model download helper ─────────────────────────────────────────────────────
def _download_model():
    import os
    from huggingface_hub import snapshot_download

    if Path(MODEL_DIR).exists() and any(Path(MODEL_DIR).iterdir()):
        print(f"  Model cached at {MODEL_DIR}, skipping.")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN not set. Create the Modal secret first:\n"
            "  modal secret create huggingface HF_TOKEN=hf_your_token_here"
        )

    print(f"  Downloading {MODEL_ID} → {MODEL_DIR} ...")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
        token=token,
        ignore_patterns=["*.pt", "original/*"],
    )
    print("  Download complete.")


# ── Experiment class ──────────────────────────────────────────────────────────
@app.cls(
    gpu="A100",
    timeout=60 * 30,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface")],  # injects HF_TOKEN as env var
    volumes={
        "/models" : model_volume,
        "/results": results_volume,
    },
)
class TurboQuantExperiment:

    @modal.enter()
    def load(self):
        import sys, os, torch
        sys.path.insert(0, "/root")

        from transformers import AutoTokenizer, AutoModelForCausalLM

        _download_model()
        model_volume.reload()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype       = torch.float16 if self.device == "cuda" else torch.float32
        token       = os.environ.get("HF_TOKEN")

        print(f"  Loading {MODEL_ID} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR, trust_remote_code=True, token=token
        )
        self.model = (
            AutoModelForCausalLM
            .from_pretrained(MODEL_DIR, torch_dtype=dtype,
                             trust_remote_code=True, token=token)
            .to(self.device)
            .eval()
        )
        print(f"  Model ready  |  GPU mem: "
              f"{torch.cuda.memory_allocated()/1024**2:.0f} MB")

    @modal.method()
    def run(self, test_bits: list[int] | None = None) -> list:
        import sys, importlib
        sys.path.insert(0, "/root")

        import experiment_1 as tq_module
        importlib.reload(tq_module)

        tq_module.RESULTS_DIR = Path(RESULTS_DIR)
        tq_module.MODEL_ID    = MODEL_ID
        if test_bits:
            tq_module.TEST_BITS = test_bits

        results = tq_module.run(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
        )

        results_volume.commit()
        return _serialize(results)


# ── Serialization ─────────────────────────────────────────────────────────────
def _serialize(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ── Local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(
    bits: str = "4,3,2",
    out : str = "./results",
):
    """
    modal run modal_app.py
    modal run modal_app.py --bits 4
    modal run modal_app.py --bits 4,3,2
    """
    test_bits = [int(b.strip()) for b in bits.split(",")]
    print(f"\nTurboQuant Novel Metrics  model={MODEL_ID}  bits={test_bits}")

    results = TurboQuantExperiment().run.remote(test_bits=test_bits)

    print("\n" + "=" * 78)
    print(f"{'Bits':<6} {'PPL Δ%':<10} {'Mean KL':<12} {'Worst L':<10} "
          f"{'Dir Err':<12} {'GQA Loss':<12} {'Recent>Old'}")
    print("-" * 78)
    for r in results:
        b   = r.get("n_bits", "?")
        kl  = r.get("attention_kl", {})
        nd  = r.get("norm_vs_direction", {})
        gqa = r.get("gqa_cross_query_consistency", {})
        tp  = r.get("token_position_degradation", {})
        ls  = r.get("per_layer_sensitivity", {})
        print(
            f"{b:<6} {r.get('ppl_delta_pct', 0):<+10.2f} "
            f"{kl.get('mean_kl', 0):<12.6f} "
            f"L{ls.get('most_sensitive_layer', '?'):<9} "
            f"{nd.get('direction_err_mean', 0):<12.6f} "
            f"{gqa.get('consistency_loss_mean', 0):<12.6f} "
            f"{'Yes' if tp.get('recent_tokens_harder') else 'No'}"
        )
    print("=" * 78)

    Path(out).mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    fname      = f"turboquant_llama_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    local_path = Path(out) / fname
    with open(local_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults mirrored locally → {local_path}")