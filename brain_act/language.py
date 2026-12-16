"""Frozen contextual encoder with learned task heads. No phrase list at runtime."""

import zlib

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel


def subwords(s):
    s = " " + s + " "
    hashes = [
        zlib.crc32(s[i : i + n].encode()) % 2048
        for n in (3, 4)
        for i in range(len(s) - n + 1)
    ]
    return (
        torch.bincount(torch.tensor(hashes, dtype=torch.long), minlength=2048)
        .float()
        .sqrt()
    )


class Language(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.tokenizer = Tokenizer.from_str(tokenizer)
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=128)
        self.bert = BertModel(BertConfig.from_dict(config), add_pooling_layer=False)
        self.read = nn.Sequential(
            nn.Linear(config["hidden_size"] * 2 + 2048, 192),
            nn.GELU(),
            nn.Linear(192, 21),
        )

    @torch.no_grad()
    def features(self, commands):
        texts = [" ".join(s.lower().split()) for s in commands]
        enc = self.tokenizer.encode_batch(texts)
        mask = torch.tensor([v.attention_mask for v in enc])
        ctx = self.bert(
            torch.tensor([v.ids for v in enc]), attention_mask=mask
        ).last_hidden_state
        avg = (ctx * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        grams = torch.stack([subwords(t) for t in texts])
        return torch.cat(
            [F.normalize(avg), F.normalize(ctx[:, 0]), F.normalize(grams) * 3], 1
        )

    def decode(self, x):
        return torch.stack([p.argmax(1) for p in self.read(x).split([7, 9, 5], 1)], 1)

    def forward(self, command):
        return self.decode(self.features([command]))[0]
