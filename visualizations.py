from transformer_lens import HookedTransformer, utils
import torch, torch.nn as nn
from train_tuned_lens import Lens


model = HookedTransformer.from_pretrained("gpt2-small")
device = torch.device('cpu')

# reload into a fresh ModuleList
def load_lenses(path, d_model, n_layers):
    state_dicts = torch.load(path, map_location=device)
    loaded = nn.ModuleList([Lens(d_model) for _ in range(n_layers)]).to(device)
    for L in range(n_layers):
        loaded[L].load_state_dict(state_dicts[f"L{L}"])
    return loaded

# usage
loaded_lenses = load_lenses("tuned_lenses_gpt2_small.pt", model.cfg.d_model, model.cfg.n_layers)







