"""Compare the adapted K562 output with the pinned authors' implementation.

The verified public weights are used only for this numerical equivalence check.
They never initialize the task experiments.
"""

import argparse
import ast
import io
import json
import math
import tarfile
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .malinois import MalinoisK562
from .prepare import digest


def verify(directory):
    archive = directory / "malinois_artifacts.tar.gz"
    assert digest(archive) == "375142a714e7df73c463b46113a65210"
    with tarfile.open(archive) as source:
        payload = source.extractfile("artifacts/torch_checkpoint.pt").read()
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    namespace = {"torch": torch, "nn": nn, "math": math, "OrderedDict": OrderedDict,
                 "ptl": SimpleNamespace(LightningModule=nn.Module), "loss_functions": nn}
    classes = {"Conv1dNorm", "LinearNorm", "GroupedLinear", "RepeatLayer", "BranchedLinear",
               "get_padding", "BassetBranched"}
    # Only extract the required definitions from the already inspected, pinned
    # upstream source; no Lightning dependency or repository initialization.
    for name in ("custom_layers.py", "basset.py"):
        tree = ast.parse((directory / name).read_text())
        selected = [node for node in tree.body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in classes]
        exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), namespace)
    params = vars(checkpoint["model_hparams"]).copy()
    params.update(loss_criterion="MSELoss", loss_args={})
    reference = namespace["BassetBranched"](**params).eval()
    reference.load_state_dict(checkpoint["model_state_dict"])
    adapted = MalinoisK562().eval()
    adapted.load_published_state(checkpoint["model_state_dict"])
    torch.manual_seed(21)
    codes = torch.randint(4, (24, 200), dtype=torch.uint8)
    padded = torch.cat((adapted.left.expand(len(codes), -1), codes.long(),
                        adapted.right.expand(len(codes), -1)), dim=1)
    one_hot = torch.nn.functional.one_hot(padded, 4).transpose(1, 2).float()
    errors = {}
    with torch.inference_mode():
        expected = reference(one_hot)[:, 0]
        errors["cpu_max_absolute_error"] = (expected - adapted(codes)).abs().max().item()
        torch.testing.assert_close(expected, adapted(codes), rtol=1e-5, atol=1e-5)
        if torch.backends.mps.is_available():
            actual = adapted.to("mps")(codes.to("mps")).cpu()
            errors["mps_vs_reference_cpu_max_absolute_error"] = (expected - actual).abs().max().item()
            torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-4)
    return {"checkpoint_md5": digest(archive), "model_hparams": vars(checkpoint["model_hparams"]),
            "source_sha256": {name: digest(directory / name, "sha256")
                              for name in ("basset.py", "custom_layers.py")}, **errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    result = verify(args.directory)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
