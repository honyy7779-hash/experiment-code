"""Load compact checkpoints or import the two original PyTorch state dicts."""
from pathlib import Path
import hashlib
import torch
from .model import MultiDismantler

DIGESTS = {"unit": "768fca7b6c4f61b143217d0fa126f0d957aea92574967da3ca7f209593aa522e",
           "degree": "1ae1a379c4992bb81559869b34e0f2691543e1dbe427869267455010fd5353f1"}


def load_compact(file):
    checkpoint = torch.load(file, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    model = MultiDismantler(config["dim"])
    model.load_state_dict(checkpoint["model"])
    return model.cuda().eval(), config["cost"], checkpoint["metrics"]


def load_reference(repo, cost):
    folder = Path(repo) / "code" / f"MultiDismantler_{cost}_cost" / "models"
    if cost == "unit":
        folder /= "g0.5_TORCH-Model_GMM_30_50"
    ckpt = folder / "nrange_30_50_iter_100000.ckpt"
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != DIGESTS[cost]:
        raise ValueError("unexpected reference weights, check upstream commit")
    original = torch.load(ckpt, weights_only=True, map_location="cpu")
    attn = "layerNodeAttention_weight."
    params = {
        "initial.weight": original["w_n2l"].T,
        "local.weight": original["p_node_conv2"].T,
        "neighbor.weight": original["p_node_conv"].T,
        "combine.weight": original["p_node_conv3"].T,
        "project.weight": original[attn+"trans"].T,
        "project.bias": original[attn+"bias"],
        "relation.weight": original[attn+"logis.parameter.weight"],
        "relation.bias": original[attn+"logis.parameter.bias"],
        "cross.weight": original["cross_product"].T,
        "hidden.weight": original["h1_weight"].T,
        "readout.weight": original["h2_weight"].T,
        "layer.0.weight": original["w_layer1"].T,
        "layer.2.weight": original["w_layer2"].T,
    }
    if cost == "unit":
        # The upstream unit model duplicates x. Convert [x,x]W to [x,1]W'.
        w = params["initial.weight"]
        params["initial.weight"] = torch.stack((w.sum(1), torch.zeros_like(w[:, 0])), 1)
    model = MultiDismantler(64)
    model.load_state_dict(params)
    return model.cuda().eval()
