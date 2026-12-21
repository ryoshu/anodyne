"""Small offline causal model and factual stream for exercising the full pipeline."""

from __future__ import annotations

import re
from types import SimpleNamespace

import torch
from torch import nn

from .data import ArcQuestion, FactExample


class Tokenizer:
    def __init__(self):
        self.vocab = {"<bos>": 0}
        self.id_to_token = {0: "<bos>"}
        self.eos_token_id = None

    def __call__(self, text, return_tensors=None, add_special_tokens=True, return_offsets_mapping=False):
        words = list(re.finditer(r"\w+|[^\w\s]", text))
        ids = []
        for word in words:
            token = word.group()
            if token not in self.vocab:
                idx = len(self.vocab)
                self.vocab[token] = idx
                self.id_to_token[idx] = token
            ids.append(self.vocab[token])
        offsets = [(word.start(), word.end()) for word in words]
        if add_special_tokens:
            ids.insert(0, 0)
            offsets.insert(0, (0, 0))
        result = {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def encode(self, text, add_special_tokens=False):
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def decode(self, ids, skip_special_tokens=True):
        tokens = [self.id_to_token.get(int(idx), "") for idx in ids if not (skip_special_tokens and int(idx) == 0)]
        return " ".join(tokens)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(12, 16, bias=False)
        self.mlp.down_proj = nn.Linear(16, 12, bias=False)

    def forward(self, x):
        context = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
        return x + self.mlp.down_proj(torch.tanh(self.mlp.up_proj(context)))


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.config = SimpleNamespace(_commit_hash="synthetic")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(), Layer()])
        self.embedding = nn.Embedding(vocab, 12)
        self.output = nn.Linear(12, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        x = self.embedding(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.output(x))


def fixture(args):
    torch.manual_seed(0)
    tokenizer = Tokenizer()
    facts = []
    for relation in range(8):
        for i in range(8):
            subject = f"thing{relation}x{i}"
            fact = FactExample(relation * 8 + i, subject, f"{subject} is near",
                               f"place{i % 4} region", f"relation{relation}",
                               [f"Ignore this sentence. Near {subject} is"], [])
            facts.append(fact)
            for text in (fact.prompt, fact.target_true, *fact.paraphrase_prompts):
                tokenizer(text)
    text_ids = [tokenizer(f"Together place{i % 4} and region {i}.", return_tensors="pt")["input_ids"]
                for i in range(10)]
    arc = [ArcQuestion("Which place is near?", ["place0", "place1"], 1)]
    for text in (arc[0].question, "Answer:", *arc[0].choices):
        tokenizer(text)
    model = Model(len(tokenizer.vocab)).to(device=args.device, dtype=args.dtype).eval()
    cov = {layer: torch.diag(torch.linspace(0.5, 2.0, 16)) for layer in args.layers}
    return model, tokenizer, facts, cov, cov if args.spectral else {}, {
        "WT2": text_ids[:1], "C4": text_ids[1:2]}, text_ids[2:6], text_ids[6:10], arc
