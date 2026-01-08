#%%
# Minimal tuned-lens training with TransformerLens (GPT-2 small)
# Trains all layers' lenses jointly on KL(student || teacher) for mini-batches.

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformer_lens import HookedTransformer
import os
import math
import json
from typing import Tuple, Dict, List, Optional
from contextlib import nullcontext

#%% --------------------
# Setup
# --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "gpt2-small"
model = HookedTransformer.from_pretrained(model_name, device=device)
model.eval().requires_grad_(False)

d_model   = model.cfg.d_model
n_layers  = model.cfg.n_layers
vocab_sz  = model.cfg.d_vocab

class Lens(nn.Module):
    """Affine map to align layer-L residual to final-layer basis, then ln_final + unembed."""
    def __init__(self, d):
        super().__init__()
        self.aff = nn.Linear(d, d, bias=True)
    def forward(self, h):                              # h: [B, T, d]
        h_proj = self.aff(h)
        h_hat  = model.ln_final(h_proj)
        return model.unembed(h_hat)                    # logits: [B, T, V]

lenses = nn.ModuleList([Lens(d_model) for _ in range(n_layers)]).to(device)

#%% --------------------
# Data
# --------------------
ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:5%]")
texts = [t for t in ds["text"] if t.strip()]

def batches(iterable, bsz):
    for i in range(0, len(iterable), bsz):
        yield iterable[i:i+bsz]

def tokenize_batch(batch_texts, max_len=128):
    toks = model.to_tokens(batch_texts, prepend_bos=True)[:, :max_len+1].to(device)
    x = toks[:, :-1]  # inputs
    y = toks[:,  1:]  # next-token labels
    return x, y

#%% --------------------
# Train
# --------------------
opt   = torch.optim.AdamW(lenses.parameters(), lr=1e-3)
kldiv = nn.KLDivLoss(reduction="batchmean")

def train(num_steps=400, batch_size=8, seq_len=128, log_every=50):
    step = 0
    text_iter = batches(texts, batch_size)
    for batch_texts in text_iter:
        # 1) Tokenize
        x, _ = tokenize_batch(batch_texts, max_len=seq_len)      # [B, T]
        # 2) Forward with cache
        final_logits, cache = model.run_with_cache(x, remove_batch_dim=False)
        # 3) Teacher distribution (detach)
        teacher_probs = torch.softmax(final_logits[:, :-1, :].detach(), dim=-1)  # [B, T, V]
        # 4) Student: per-layer tuned lens
        per_layer_kl = []
        for L in range(n_layers):
            hL = cache[f"blocks.{L}.hook_resid_post"][:, :-1, :]                 # [B, T, d]
            student_log = torch.log_softmax(lenses[L](hL), dim=-1)               # [B, T, V]
            per_layer_kl.append(kldiv(student_log, teacher_probs))
        loss = torch.stack(per_layer_kl).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        step += 1
        if step % log_every == 0:
            print(f"step {step:5d} | KL={loss.item():.4f}")
        if step >= num_steps:
            break

    # Save one file containing all layer lenses
    torch.save({f"L{L}": lenses[L].state_dict() for L in range(n_layers)},
               "tuned_lenses_gpt2_small.pt")

train(num_steps=400, batch_size=8, seq_len=128, log_every=50)

#%% --------------------
# Quick eval: tuned vs logit lens perplexity by layer
# --------------------
@torch.no_grad()
def eval_ppl(batch_texts, seq_len=128):
    # tokenize and build label mask
    toks = model.to_tokens(batch_texts, prepend_bos=True)[:, :seq_len+1].to(device)  # [B, T+1]
    x = toks[:, :-1]                                   # [B, T]
    y = toks[:,  1:]                                   # [B, T]
    # attention mask for tokens we want to score (exclude pad)
    attn = (x != model.tokenizer.pad_token_id) if model.tokenizer.pad_token_id is not None else torch.ones_like(x)
    label_mask = attn.bool()                           # [B, T]
    # run model with cache
    final_logits, cache = model.run_with_cache(x, remove_batch_dim=False)
    B, T = x.shape

    ppl_tuned, ppl_logit = [], []
    for L in range(n_layers):
        hL = cache[f"blocks.{L}.hook_resid_post"][:, :T, :]      # [B, T, d]
        # tuned
        tl_logits = lenses[L](hL)                                # [B, T, V]
        tl_logits = tl_logits.reshape(-1, vocab_sz).contiguous()
        y_flat = y.reshape(-1).contiguous()
        mask_flat = label_mask.reshape(-1)
        y_flat_masked = y_flat.masked_fill(~mask_flat, -100)     # ignore pads
        tl_loss = nn.functional.cross_entropy(tl_logits, y_flat_masked, ignore_index=-100)
        ppl_tuned.append(torch.exp(tl_loss).item())
        # logit lens
        ll_logits = model.unembed(model.ln_final(hL)).reshape(-1, vocab_sz).contiguous()
        ll_loss = nn.functional.cross_entropy(ll_logits, y_flat_masked, ignore_index=-100)
        ppl_logit.append(torch.exp(ll_loss).item())
    return ppl_tuned, ppl_logit


eval_batch = texts[:8]
p_tuned, p_logit = eval_ppl(eval_batch)
print("tuned perplexity by layer:", [round(p, 2) for p in p_tuned])
print("logit perplexity by layer:", [round(p, 2) for p in p_logit])

#%% ---------------------------
# save all lenses
# -----------------------------

save_path = f"tuned_lenses_{model_name}.pt"
torch.save({f"L{L}": lenses[L].state_dict() for L in range(n_layers)}, save_path)
print(f"Saved tuned lenses -> {save_path} in {os.getcwd()}")

#%% --------------------------
# SVD + Projections
# ----------------------------


# Testing H0





