"""Load the trained character model and sample new text."""
import torch
from .data import ART
from .models import CharLSTM


def load_generator():
    checkpoint=torch.load(ART/"char-lstm.pt",map_location="cpu",weights_only=True)
    model=CharLSTM(len(checkpoint["vocab"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval(),checkpoint["vocab"]


@torch.no_grad()
def generate(model, vocab, seed="To be", length=200, temperature=.8, random_seed=42):
    if not seed or not 1 <= length <= 1000 or not .1 <= temperature <= 2:
        raise ValueError("Enter a seed, length 1–1000 and temperature 0.1–2.")
    lookup={c:i for i,c in enumerate(vocab)}
    unknown=set(seed)-set(lookup)
    if unknown:
        raise ValueError("Seed contains characters outside the training vocabulary.")
    rng=torch.Generator().manual_seed(random_seed)
    tokens=torch.tensor([[lookup[c] for c in seed]],dtype=torch.long)
    logits,state=model(tokens)
    result=seed
    for _ in range(length):
        probabilities=(logits[0,-1]/temperature).softmax(0)
        index=int(torch.multinomial(probabilities,1,generator=rng))
        result+=vocab[index]
        logits,state=model(torch.tensor([[index]]),state)
    return result
