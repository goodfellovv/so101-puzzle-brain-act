"""Neural confidence for a request with an out-of-catalogue option."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.phrase_policy import LocalPhrases


class RequestEvidence(nn.Module):
    """Learn whether the best match covers the same local text fragments."""

    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(
            nn.Linear(34, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    @staticmethod
    def features(queries, keys, attention):
        dots = F.linear(queries, keys.flatten(0, 1))
        coverage = dots.amax(1).unflatten(-1, (-1, 16))
        agreement = (coverage * attention).sum(-1)
        scores = agreement.unflatten(-1, (-1, 4)).amax(-1)
        winner = agreement.argmax(1)
        selected = coverage.gather(1, winner[:, None, None].expand(-1, 1, 16)).squeeze(
            1
        )
        weights = attention.index_select(0, winner)
        best = scores.topk(2, 1).values
        evidence = torch.cat(
            [
                (1 - selected) * 8,
                weights * 8,
                (1 - best[:, :1]) * 16,
                (best[:, :1] - best[:, 1:]) * 8,
            ],
            1,
        )
        return scores - best[:, :1], evidence

    def forward(self, logits, evidence):
        return torch.cat([logits, self.vote(evidence)], 1)


class OptionalRequest(LocalPhrases):
    """One additional learned category that selects no registered picture."""

    def __init__(self, encoder, examples, classifier):
        super().__init__(encoder, examples)
        self.classifier = classifier

    def features(self, text):
        features = self.encoder.encode(text)
        queries = F.normalize(self.encoder.key(features), dim=-1)
        return self.classifier.features(queries, self.key, self.vote)

    def forward(self, text):
        return self.classifier(*self.features(text))
