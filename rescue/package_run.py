"""Preserve completed results and losslessly archived selected model states."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

from .prepare import digest


def package(root, destination):
    root = root.resolve()
    destination.mkdir()
    protocol = json.loads((root / "protocol.json").read_text())
    expected_sources = protocol["source_sha256"].copy()
    amendment_path = root / "protocol-amendment-01.json"
    if amendment_path.is_file():
        amendment = json.loads(amendment_path.read_text())
        expected_sources["transfer.py"] = amendment["new_transfer_sha256"]
    for name, expected in expected_sources.items():
        if digest(Path(__file__).with_name(name), "sha256") != expected:
            raise ValueError(f"Unrecorded source change: {name}")
    upstream = json.loads((root / "pretraining/results.json").read_text())
    selected_encoder = root / "pretraining" / upstream["selected_checkpoint"]
    assert digest(selected_encoder, "sha256") == upstream["checkpoint_sha256"]
    runs = sorted(p for p in root.glob("seed-*-fold-*") if p.is_dir())
    if len(runs) != 15 or any(not (p / "results.json").is_file() for p in runs):
        raise ValueError("All fifteen evaluated fold/seed blocks are required")
    for path in runs:
        settings = json.loads((path / "settings.json").read_text())
        assert settings["initializer_sha256"] == upstream["checkpoint_sha256"]
        for name, expected in settings["source_sha256"].items():
            assert expected == expected_sources[name]
    for selection in (root, root / "activity-selection"):
        audit = json.loads((selection / "independent-audit.json").read_text())
        assert audit["checks"]["prediction_rows_checked"] == 361602
        assert audit["checks"]["maximum_saved_metric_discrepancy"] < 5e-6
    files, links = [], []
    for source in sorted(root.rglob("*")):
        target = destination / source.relative_to(root)
        if source.is_symlink():
            resolved = source.resolve().relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            relative = os.path.relpath(destination / resolved, target.parent)
            target.symlink_to(relative, target_is_directory=source.is_dir())
            links.append({"path": str(target.relative_to(destination)), "target": relative})
        elif source.is_file() and source.suffix != ".pt":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            expected = digest(source, "sha256")
            assert digest(target, "sha256") == expected
            files.append({"path": str(target.relative_to(destination)), "bytes": target.stat().st_size,
                          "sha256": expected})
    controller_log = root.with_suffix(".log")
    if controller_log.is_file():
        target = destination / "controller.log"
        shutil.copy2(controller_log, target)
        files.append({"path": target.name, "bytes": target.stat().st_size, "sha256": digest(target, "sha256")})
    models = [selected_encoder] + [p for run in runs for p in sorted(run.glob("*.pt"))]
    assert len(models) == 61
    archive_path = destination / "selected-models.tar.gz"
    seen, model_manifest = {}, []
    with tarfile.open(archive_path, "x:gz") as archive:
        for source in models:
            relative = str(source.relative_to(root))
            sha = digest(source, "sha256")
            if sha in seen:
                info = tarfile.TarInfo(relative)
                info.type = tarfile.LNKTYPE
                info.linkname = seen[sha]
                archive.addfile(info)
            else:
                archive.add(source, arcname=relative, recursive=False)
                seen[sha] = relative
            model_manifest.append({"path": relative, "bytes": source.stat().st_size, "sha256": sha,
                                   "canonical_archive_member": seen[sha]})
    checked = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if member.islnk():
                checked[member.name] = checked[member.linkname]
            else:
                with archive.extractfile(member) as stream:
                    checked[member.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert all(checked[row["path"]] == row["sha256"] for row in model_manifest)
    files.append({"path": archive_path.name, "bytes": archive_path.stat().st_size,
                  "sha256": digest(archive_path, "sha256")})
    manifest = {"source_run_root": str(root), "files": files, "directory_links": links,
                "models": model_manifest, "unique_model_contents": len(seen),
                "model_archive": archive_path.name,
                "model_archive_verification": "All regular members rehashed; duplicate members refer to verified identical contents.",
                "source_verification": protocol.get("source_verification",
                    "All controller-recorded Python sources match, with the documented transfer amendment applied. Every task fit records the amended version and the same encoder."),
                "raw_input_boundary": "Public raw archives, the original screen table, quartet export and prepared arrays remain in the experiment cache. Their checksums and row provenance are retained in the adjacent upstream-data audit.",
                "usage": "Extract selected-models.tar.gz into this directory to restore model paths. This archive contains the selected encoder and all sixty task checkpoints for both selection rules; unselected upstream epochs remain cached."}
    with (destination / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    print({"copied_files": len(files), "model_paths": len(models), "unique_models": len(seen),
           "model_archive_bytes": archive_path.stat().st_size,
           "copied_bytes": sum(row["bytes"] for row in files)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.run_root, args.destination)


if __name__ == "__main__":
    main()
