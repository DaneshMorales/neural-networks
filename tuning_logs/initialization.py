"""Explicit RBM initialization helpers for cross-size tuning trials."""

import torch

from models.nn_state import Model


def embed_rbm(target, checkpoint):
    """Copy a smaller raw qubit RBM, adding independent |+> qubits and idle nodes.

    Require n/m/nh not to decrease, matching raw d-ary qubit encodings, and both
    model types RBM. Extra reference bits follow the original reference bits;
    original input bits follow the NEW reference block. Added hidden rows are
    zero. This preserves the state up to pure extra factors and global phase.

    Parameters are copied in place into the live QuCumber tensors. This does not
    change p or run training. The caller chooses p and any subsequent jitter.
    """
    source = Model(checkpoint["problem"])
    source.setParams(checkpoint["position"])
    before, after = source.problemConfig, target.problemConfig
    for config in (before, after):
        if (
            config["modelType"] != "RBM"
            or config.get("basisType", "raw") != "raw"
            or config["encoding"] != "d-ary"
            or config.get("dR", 2) != 2
            or config.get("dA", 2) != 2
        ):
            raise ValueError("Embedding requires raw d-ary qubit RBMs.")
    old_h, new_h = before["modelSpec"]["nh"], after["modelSpec"]["nh"]
    if after["m"] < before["m"] or after["n"] < before["n"] or new_h < old_h:
        raise ValueError("Embedding cannot reduce m, n, or nh.")
    columns = list(range(before["m"])) + list(
        range(after["m"], after["m"] + before["n"])
    )
    columns = torch.tensor(
        columns, dtype=torch.long, device=target.getParams()[0].device
    )
    old = dict(zip(source.parameterNames, source.getParams()))
    with torch.no_grad():
        for name, destination in zip(target.parameterNames, target.getParams()):
            origin = old[name].to(device=destination.device, dtype=destination.dtype)
            destination.zero_()
            if name.endswith("weights"):
                destination[:old_h].index_copy_(1, columns, origin)
            elif name.endswith("visible_bias"):
                destination.index_copy_(0, columns, origin)
            elif name.endswith("hidden_bias"):
                destination[:old_h].copy_(origin)
            else:
                raise ValueError(f"Unknown RBM parameter: {name}")
    return dict(
        source_m=before["m"],
        source_n=before["n"],
        source_nh=old_h,
        target_m=after["m"],
        target_n=after["n"],
        target_nh=new_h,
        added_reference=after["m"] - before["m"],
        added_input=after["n"] - before["n"],
        added_hidden=new_h - old_h,
        extra_qubit_state="independent |+>",
    )
