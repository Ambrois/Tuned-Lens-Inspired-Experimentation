# pip install transformers tuned-lens datasets torch
import torch as t, torch.nn.functional as F, numpy as np, math, random
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tuned_lens.nn.lenses import TunedLens

SEED=1337; random.seed(SEED); np.random.seed(SEED); t.manual_seed(SEED)
MODEL="gpt2"; DEVICE="cuda" if t.cuda.is_available() else "cpu"
ENERGY_FRACS=[0.7,0.8,0.9,0.95]
N_PROMPTS=256        # increase for more power
SEQ_LEN=256          # keep fixed window
BATCH_SIZE=8

tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,output_hidden_states=True).to(DEVICE).eval()
lens=TunedLens.from_model_and_pretrained(model)

@t.no_grad()
def svd_projectors(U, frac):
    Q,S,Vt=t.linalg.svd(U.float(), full_matrices=False)
    V=Vt.T
    energy=(S**2); k=int((energy.cumsum(0)/energy.sum()<=frac).sum().item())
    Vk=V[:,:k]; Vperp=V[:,k:]
    Pk=Vk@Vk.T
    Pperp=Vperp@Vperp.T if Vperp.numel() else t.zeros_like(Pk)
    return Pk, Pperp, k, float((energy[:k].sum()/energy.sum()).item())

U=model.get_output_embeddings().weight.data
proj_cache={f:svd_projectors(U,f) for f in ENERGY_FRACS}

def kl(p_logits, q_logits):
    p=F.log_softmax(p_logits,dim=-1); q=F.log_softmax(q_logits,dim=-1)
    return F.kl_div(p,q,log_target=True,reduction="batchmean").item()

def batchify(ids, bs):
    for i in range(0, ids.size(0), bs):
        yield ids[i:i+bs]

def rand_ortho(d):
    A=t.randn(d,d,device=DEVICE)
    Q,_=t.linalg.qr(A, mode="reduced")
    return Q

@t.no_grad()
def run_suite(energy_frac, rotation_control=False):
    Pk,Pperp,k,expl=proj_cache[energy_frac]
    Pk=Pk.to(DEVICE); Pperp=Pperp.to(DEVICE)
    R=None
    if rotation_control:
        R=rand_ortho(Pk.size(0))
    ks_rm_int=[]; ks_rm_out=[]

    ds=load_dataset("wikitext","wikitext-2-raw-v1", split="test")
    texts=[]
    for x in ds["text"]:
        x=x.strip()
        if x: texts.append(x)
        if len(texts)>=N_PROMPTS: break
    enc=tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=SEQ_LEN)
    ids=enc.input_ids.to(DEVICE)

    for batch in batchify(ids,BATCH_SIZE):
        out=model(batch)
        hiddens=out.hidden_states  # list len=n_layers+1
        Vocab=model.get_output_embeddings().weight.size(0)
        for L in range(1,len(hiddens)):
            h=hiddens[L].float()  # [B,T,d]
            if R is not None:
                # rotate hidden states only; projectors unchanged -> should destroy your effect
                h=(h@R)

            base=lens(h, idx=L-1)                      # [B,T,V]
            B,T,V=base.shape
            d=h.size(-1); flat=h.reshape(-1,d)
            hout=(flat@Pk).reshape_as(h)
            hint=(flat@Pperp).reshape_as(h)

            li=lens(hout, idx=L-1)                     # keep output subspace
            lo=lens(hint, idx=L-1)                     # keep internal subspace

            base_=base[:,:-1].reshape(-1,V)
            li_=li[:,:-1].reshape(-1,V)
            lo_=lo[:,:-1].reshape(-1,V)
            ks_rm_int.append((L-1,kl(base_,li_)))
            ks_rm_out.append((L-1,kl(base_,lo_)))

    return k, expl, np.array(ks_rm_int), np.array(ks_rm_out)

def summarize(arr):
    # arr: [N,2] with (layer, value)
    layers=sorted(set(arr[:,0].astype(int)))
    out=[]
    for L in layers:
        vals=arr[arr[:,0]==L][:,1].astype(float)
        m=vals.mean(); s=vals.std(ddof=1); n=len(vals)
        lo,hi=np.quantile(vals,[0.25,0.75])
        out.append((L,n,m,s,lo,hi))
    return out

def print_table(tag, stats):
    print(f"\n{tag}")
    print("layer n mean std p25 p75")
    for L,n,m,s,lo,hi in stats:
        print(f"{L:2d}  {n:3d} {m:.3f} {s:.3f} {lo:.3f} {hi:.3f}")

def paired_effect(a,b):
    # a,b same layers order; return per-sample diff and summary
    assert a.shape==b.shape
    dif=a[:,1]-b[:,1]
    return dif.mean(), dif.std(ddof=1), np.quantile(dif,[0.025,0.975])

for frac in ENERGY_FRACS:
    k,expl,rm_int,rm_out=run_suite(frac, rotation_control=False)
    s_int=summarize(rm_int); s_out=summarize(rm_out)
    print(f"\n[H0 robust] energy_frac={frac} -> k={k}, explained={expl:.3f}, samples={len(rm_int)}")
    print_table("KL when removing INTERNAL (keep S_k)", s_int)
    print_table("KL when removing OUTPUT (keep S_k^⊥)", s_out)
    # paired stats across identical (layer,batch) samples:
    # sort to align
    idx_int=np.lexsort((rm_int[:,0],)); idx_out=np.lexsort((rm_out[:,0],))
    rm_int_s=rm_int[idx_int]; rm_out_s=rm_out[idx_out]
    m,sd,ci=paired_effect(rm_out_s, rm_int_s)  # output minus internal
    print(f"ΔKL = KL(remove_output) - KL(remove_internal): mean={m:.3f} sd={sd:.3f} 95%CI=({ci[0]:.3f},{ci[1]:.3f})")

    # rotation control
    kR,explR,rm_intR,rm_outR=run_suite(frac, rotation_control=True)
    mR,sdR,ciR=paired_effect(np.sort(rm_outR,axis=0), np.sort(rm_intR,axis=0))
    print(f"[Rotation control] ΔKL mean={mR:.3f} sd={sdR:.3f} 95%CI=({ciR[0]:.3f},{ciR[1]:.3f})  (should shrink toward 0)")

