"""A second learned comparison on the highest scoring text embedding."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.phrase_policy import LocalPhrases


class RequestAlignment(nn.Module):
    """Learn a dynamic convolutional kernel from an enrolled command."""

    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(256, 24, padding_idx=0)
        self.salience = nn.Embedding(256, 1)
        self.position = nn.Parameter(torch.zeros(1, 96))
        self.recognize = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))

    def importance(self, examples):
        return self.salience((examples * 128).long()).squeeze(-1) + self.position

    def encode(self, text):
        features = self.byte((text * 128).long())
        return F.normalize(features, dim=-1).transpose(1, 2)

    def forward(self, query, examples):
        weights = self.importance(examples).sigmoid()
        template = self.encode(examples) * F.normalize(weights, p=1, dim=1)[:, None]
        source = self.encode(query)
        batch = len(source)
        response = F.conv1d(
            source.flatten(0, 1)[None],
            template,
            padding=source.size(2) - 1,
            groups=batch,
        )
        evidence = response.squeeze(0).amax(1, keepdim=True)
        return self.recognize(32 * (1 - evidence))


class RankedRequest(LocalPhrases):
    """Additional output category participates in the same neural decision."""

    def __init__(self, encoder, examples, classifier):
        super().__init__(encoder, examples)
        self.register_buffer("prompts", examples[::4].clone())
        self.classifier = classifier

    def forward(self, text):
        scores = super().forward(text)
        best, index = scores.max(1, keepdim=True)
        selected = self.prompts.index_select(0, index.flatten())
        return torch.cat([scores - best, self.classifier(text, selected)], 1)


class GroupRequest(LocalPhrases):
    """Match the selected target against each of its registered prompt embeddings."""

    def __init__(self, encoder, examples, classifier):
        super().__init__(encoder, examples)
        self.register_buffer("prompts", examples.unflatten(0, (-1, 4)))
        self.classifier = classifier

    def forward(self, text):
        scores = super().forward(text)
        best, index = scores.max(1, keepdim=True)
        selected = self.prompts.index_select(0, index.flatten())
        queries = text[:, None].expand_as(selected).flatten(0, 1)
        evidence = self.classifier(queries, selected.flatten(0, 1))
        missing = evidence.view(len(text), 4).amin(1, True)
        return torch.cat([scores - best, missing], 1)
