"""U295. Repeat U292 and U293 with all four registered prompt embeddings."""

import random

import torch

from brain_act.ranked_request import GroupRequest, RankedRequest, RequestAlignment
from evaluate import checksum
from reference_setup import names
from training.kit_data import prepare
from training.unseen_alignment import PATH
from training.unseen_byte_attention import predict
from training.unseen_phrases import DEV
from training.unseen_six import prompts
from training.unseen_texture import read
from training.unseen_unknown import batch, encoder, evaluate

DIGEST = "2c63939a4db586ceab27394dc200b563cce3dcd4cc4c59249e3283798abeb691"


@torch.inference_mode()
def run():
    prepare()
    assert checksum(PATH) == DIGEST
    layer = RequestAlignment()
    layer.load_state_dict(read(PATH))
    model = encoder()
    keys = names(prompts())
    old = RankedRequest(model, keys, layer)
    before = predict(old, keys)
    for i in torch.where(before != torch.arange(36).repeat_interleave(4))[0]:
        word = bytes((keys[i] * 128).int().tolist()).rstrip(b"\0").decode()
        print("previous", int(i), word, "selected", int(before[i]), flush=True)
    rng = random.Random(624948)
    pos = neg = 0
    for i in range(10):
        q, ref = batch(rng, DEV, 32)
        net = GroupRequest(model, ref, layer)
        actual = predict(net, q)
        pos += int((actual[:32] == torch.arange(32)).sum())
        neg += int((actual[32:] == 32).sum())
    print("known", pos, "unknown", neg, "met", pos >= 306 and neg >= 304, flush=True)
    evaluate(PATH, RequestAlignment, GroupRequest)


if __name__ == "__main__":
    run()
