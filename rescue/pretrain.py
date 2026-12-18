"""Train a common K562 encoder on audited upstream data, with no task labels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .audit_results import diagnostic
from .malinois import MalinoisK562
from .prepare import digest


@torch.inference_mode()
def predict(model, codes, device, batch=256):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x in codes.split(batch)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    args.run_directory.mkdir()
    audit = json.loads((args.dataset_directory / "audit.json").read_text())
    dataset = args.dataset_directory / "dataset.npz"
    if digest(dataset, "sha256") != audit["dataset_sha256"]:
        raise ValueError("Upstream data differ from exclusion audit")
    seed = 11084762
    protocol = {"seed": seed, "max_epochs": args.epochs, "min_epochs": 8,
                "early_stopping_patience": 6, "batch_size": args.batch_size,
                "model": "published Malinois K562 branch, random initialization",
                "training": "raw K562 activity, smooth L1 beta .5, AdamW lr .001 weight decay .01",
                "augmentation": "random reverse complement of complete padded reporter, probability .5",
                "sampling": "one shuffled visit per sequence plus one extra for activity >= .5",
                "selection": "minimum full chromosome-validation activity loss",
                "scheduler": "ReduceLROnPlateau factor .5 patience 2",
                "competence_gate": "upstream chromosome validation Spearman > .5 and R2 > .25",
                "task_data_used": "sequence identities for exclusion only; no task activities",
                "dataset_sha256": audit["dataset_sha256"],
                "source_sha256": {n: digest(Path(__file__).with_name(n), "sha256")
                                  for n in ("pretrain.py", "malinois.py", "upstream_data.py")},
                "interpretation": "exploratory clean upstream initialization for the existing task folds"}
    with (args.run_directory / "protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    array = np.load(dataset)
    train, validation = array["partition"] == 0, array["partition"] == 1
    codes = torch.from_numpy(array["codes"][train])
    values = torch.from_numpy(array["values"][train])
    val_codes, val_values = torch.from_numpy(array["codes"][validation]), array["values"][validation]
    indices = np.concatenate((np.arange(len(codes)), np.flatnonzero(values.numpy() >= .5)))
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("mps")
    model = MalinoisK562().to(device)
    with torch.no_grad():
        model.activity[-1].bias.fill_(float(values.mean()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2)
    best, selected, stale, history = float("inf"), None, 0, []
    start = time.monotonic()
    with (args.run_directory / "history.jsonl").open("x") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(indices)
            loss_sum, seen_examples = 0., 0
            for begin in range(0, len(order), args.batch_size):
                ix = order[begin:begin + args.batch_size]
                if len(ix) < 2:
                    continue
                reverse = torch.from_numpy(rng.random(len(ix)) < .5).to(device)
                prediction = model(codes[ix].to(device), reverse=reverse)
                loss = F.smooth_l1_loss(prediction, values[ix].to(device), beta=.5)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite upstream loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(ix)
                seen_examples += len(ix)
                if begin % (args.batch_size * 500) == 0:
                    print("epoch", epoch, "examples", begin, "/", len(order), "loss", float(loss.detach()), flush=True)
            predictions = predict(model, val_codes, device, args.batch_size)
            val = float(F.smooth_l1_loss(torch.from_numpy(predictions), torch.from_numpy(val_values), beta=.5))
            row = {"epoch": epoch, "train_activity_loss": loss_sum / seen_examples,
                   "validation_activity_loss": val, "validation": diagnostic(val_values, predictions),
                   "learning_rate": optimizer.param_groups[0]["lr"], "wall_seconds": time.monotonic() - start}
            history.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print("VALIDATION", json.dumps(row), flush=True)
            if val < best:
                best, selected, stale = val, epoch, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                with (args.run_directory / f"epoch-{epoch:02}.pt").open("xb") as f:
                    torch.save(state, f)
            else:
                stale += 1
            scheduler.step(val)
            if epoch >= 8 and stale >= 6:
                break
    selected_row = history[selected - 1]
    checkpoint = args.run_directory / f"epoch-{selected:02}.pt"
    report = {"protocol": protocol, "history": history, "selected_epoch": selected,
              "selected_checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint, "sha256"),
              "train_sequences": len(codes), "validation_sequences": len(val_codes),
              "examples_per_augmented_epoch": len(indices),
              "competence_gate_pass": selected_row["validation"]["spearman"] is not None
                                      and selected_row["validation"]["r2"] is not None
                                      and selected_row["validation"]["spearman"] > .5
                                      and selected_row["validation"]["r2"] > .25,
              "wall_seconds": time.monotonic() - start}
    with (args.run_directory / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("FINISHED", selected_row, "gate", report["competence_gate_pass"], flush=True)


if __name__ == "__main__":
    main()
