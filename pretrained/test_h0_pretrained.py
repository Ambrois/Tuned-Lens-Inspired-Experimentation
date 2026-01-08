# pip install transformers tuned-lens torch
import torch as t
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tuned_lens.nn.lenses import TunedLens
import types
from contextlib import contextmanager

# --- config ---
MODEL = "gpt2"  # any HF causal LM with a published lens
ENERGY_FRAC = 0.90  # choose k by cumulative sigma^2
DEVICE = "cuda" if t.cuda.is_available() else "cpu"

# --- load model, tokenizer, lens (pretrained from hub) ---
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, output_hidden_states=True).to(DEVICE).eval()
lens = TunedLens.from_model_and_pretrained(model)  # loads the matching lens from the hub
# docs: TunedLens.from_model_and_pretrained(model, lens_resource_id=...) :contentReference[oaicite:0]{index=0}

#%%

# --- build SVD projections of unembedding U ---
with t.no_grad():
    # HF causal LMs expose tied output embeddings as lm_head.weight
    U = model.get_output_embeddings().weight.data.float()  # [V, d]
    # thin SVD on CPU for stability
    Q, S, Vt = t.linalg.svd(U, full_matrices=False)
    V = Vt.T  # [d, d]
    # pick k by energy
    energy = (S**2)
    cum = energy.cumsum(0) / energy.sum()
    k = int((cum <= ENERGY_FRAC).sum().item())
    Vk = V[:, :k]             # output subspace basis
    Vperp = V[:, k:]          # internal subspace basis
    Pk = Vk @ Vk.T            # [d,d]
    Pperp = Vperp @ Vperp.T if Vperp.numel() else t.zeros_like(Pk)

print(f"[H0] energy_frac={ENERGY_FRAC} -> k={k}, explained={cum[k-1].item():.3f}")

# --- helpers ---
def kl(p_logits, q_logits):
    p = F.log_softmax(p_logits, dim=-1)
    q = F.log_softmax(q_logits, dim=-1)
    return F.kl_div(p, q, log_target=True, reduction="batchmean").item()

# --- run one batch and collect per-layer KLs ---
text = "The quick brown fox jumps over the lazy dog. " * 8
ids = tok(text, return_tensors="pt").input_ids[:, :256].to(DEVICE)

with t.no_grad():
    out = model(ids)
    hiddens = out.hidden_states  # tuple(len = n_layers+1); each [B, T, d]
    # skip embedding layer at index 0; layers 1..n map to transformer blocks 0..n-1
    base_kls, rm_int_kls, rm_out_kls = [], [], []
    for layer_idx in range(1, len(hiddens)):
        h = hiddens[layer_idx]  # [B, T, d]
        d = h.size(-1)

        # lens baseline
        base_logits = lens(h, idx=layer_idx-1)  # idx is zero-based block index per docs :contentReference[oaicite:1]{index=1}

        # project hidden states
        h_flat = h.reshape(-1, d).float()
        h_out = (h_flat @ Pk).reshape_as(h)
        h_int = (h_flat @ Pperp).reshape_as(h)

        # remove "internal": keep only S_k
        logits_rm_internal = lens(h_out, idx=layer_idx-1)
        # remove "output": keep only S_k^\perp
        logits_rm_output = lens(h_int, idx=layer_idx-1)

        # KL(base || ablated) averaged over tokens
        B, T, Vocab = base_logits.shape
        base = base_logits[:, :-1].reshape(-1, Vocab)
        rmi  = logits_rm_internal[:, :-1].reshape(-1, Vocab)
        rmo  = logits_rm_output[:, :-1].reshape(-1, Vocab)

        rm_int_kls.append(kl(base, rmi))
        rm_out_kls.append(kl(base, rmo))

print("Lens performance (KL, bigger means worse) when you")
print("Layer | Ablate Internals | Ablate Output")
for L, a, b in zip(range(len(rm_int_kls)), rm_int_kls, rm_out_kls):
    print(f"   {L:2d} |         KL={a:.3f} |    KL={b:.3f}")



#%% --------------------------------
# Ablating internal vs output on model
# --------------------------------


# base run once
with t.no_grad():
    base_logits = model(ids, use_cache=False).logits
    V = base_logits.size(-1)
    base_flat = F.log_softmax(base_logits[:, :-1].reshape(-1, V), dim=-1)

def collect_kls(Pproj):
    Pproj = Pproj.to(DEVICE, dtype=base_logits.dtype)
    vals = []
    for L in range(len(model.transformer.h)):
        def hook(_module, _inp, out):
            if isinstance(out, tuple):
                hs = out[0]
                return (hs @ Pproj.T,) + out[1:]
            else:
                return out @ Pproj.T
        h = model.transformer.h[L].register_forward_hook(hook)
        try:
            with t.no_grad():
                logits = model(ids, use_cache=False).logits
                ab_flat = F.log_softmax(logits[:, :-1].reshape(-1, V), dim=-1)
                vals.append(F.kl_div(base_flat, ab_flat, log_target=True,
                                     reduction="batchmean").item())
        finally:
            h.remove()
            if DEVICE == "cuda": t.cuda.synchronize()
    return vals

# collect both
kl_rm_internal = collect_kls(Pk)        # keep output subspace only
kl_rm_output   = collect_kls(Pperp)     # keep internal subspace only

# print side by side
print("\nModel KL(base || ablated):")
print("Layer | Remove Internal | Remove Output")
for i, (a, b) in enumerate(zip(kl_rm_internal, kl_rm_output)):
    print(f"{i:2d}    | {a:12.3f} | {b:12.3f}")




