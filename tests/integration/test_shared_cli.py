import numpy as np
import pytest

from geocera.artifacts import open_artifact, read_records
from geocera.config import load_config
from geocera.data.inventory import LabelSource, run_inventory
from geocera.data.split import run_split
from geocera.data.slots import lock_split
from geocera.evidence.scoring import derive_evidence
from geocera.shared import (cache_record, locked_inputs, load_prototypes, publish_shard,
                           run_prototypes, stage_identity, write_blob)
from geocera.shared_report import audit_shared

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import json
from PIL import Image

from test_inventory_cli import fixture


def test_P07_P08_artifact_audit_checks_coverage_locks_and_report(tmp_path):
    dataset, labels_file, stage0, out = (tmp_path / name for name in ("data","labels","stage0","shared"))
    config_path = Path("configs/base.json")
    config = load_config(config_path)
    cfg = config.scientific
    labels = fixture(dataset, labels_file)
    Image.new("RGB", (8, 8), (3, 20, 40)).save(dataset / "Country 000" / "also.jpg")
    run_inventory(dataset, LabelSource(labels), stage0, 124)
    run_split(stage0, stage0, config.stage0)
    lock_split(stage0, stage0, config)
    inputs = locked_inputs(stage0)
    assert len(inputs.train) == 124 and len(inputs.sources) == 1
    source, = inputs.sources
    pin = {name: {"id": name, "revision": "fixture"} for name in
           ("grounding_dino", "sam2", "dinov3", "streetclip", "depth")}
    model_lock = tmp_path / "model-lock.json"
    model_lock.write_text(json.dumps(pin))
    def publish(stage, fingerprint, rows):
        return publish_shard(out, stage, fingerprint, inputs, rows, pin, "0000-of-0001")
    def record(image_id, name, meta, **values):
        path = out / "fixture" / f"{name}.bin"
        return cache_record(path, out, image_id, write_blob(path, meta, **values))
    rows = [record(image, f"embed{i}", {}, cls=np.eye(1, 768, class_id, dtype=np.float32)[0])
            for i, (image, class_id) in enumerate((key, val["class_id"]) for key, val in sorted(inputs.train.items()))]
    embedding_config = stage_identity("embed-train", cfg, pin)
    publish("embed-train", embedding_config, rows)
    args = Namespace(config=config_path, stage0=stage0, out=out, run="baseline", model_lock=model_lock,
                     require_slurm=False)
    run_prototypes(args)
    proto, table, _ = load_prototypes(out, args.run, inputs, cfg["evidence"])
    altered = deepcopy(cfg["evidence"])
    altered["weak_confuser_gap"] = .02
    with pytest.raises(ValueError, match="fingerprint"):
        load_prototypes(out, args.run, inputs, altered)
    masks = np.zeros((1, 8, 8), bool)
    masks[:, :2] = True
    segment_fingerprint = stage_identity("segment", cfg, pin)
    seg = record(source, "seg", {"shape": [8, 8], "regions": [{"tier":"T2"}]},
                 masks=np.packbits(masks.reshape(1, -1), axis=1), protected=np.zeros(8, np.uint8))
    publish("segment", segment_fingerprint, [seg])
    depth = np.zeros((8, 8), dtype=np.uint32)
    publish("depth", stage_identity("depth", cfg, pin), [record(source, "depth", {}, raw_xor=depth)])
    descriptor = {"region_id":"r0","semantic_label":"road","area_fraction":.25,
                  "too_small":False,"variant_index":1,"controls":[]}
    cosines = np.zeros((2, 124), dtype=np.float32)
    cosines[:,0] = [.8,.7]
    raw_config = stage_identity("raw-score", cfg, pin)
    raw = record(source, "raw", {"source":source,"shape":[8,8],"regions":[descriptor],
                                 "segmentation_sha256":seg["sha256"],"config_hash":raw_config},
                 cosines=cosines, masks=np.packbits(masks.reshape(1,-1),axis=1))
    score = derive_evidence(cosines, [descriptor], 0, table["rows"][0], cfg["evidence"])
    score.update(source_id=source, raw_artifact=raw)
    from geocera.artifacts import canonical_bytes, digest
    fingerprint = digest(canonical_bytes([stage_identity("score", cfg, pin), proto.sha256, segment_fingerprint]))
    publish("score", fingerprint, [record(source,"score",score)])
    result = audit_shared(args)
    assert result["train"] == 124 and result["sources"] == 1
    manifest = open_artifact(out / "runs/baseline/shared-manifest.jsonl", "shared_manifest")
    report, = [row for row in read_records(manifest) if row["stage"] == "report"]
    stats = json.loads((out / report["path"]).read_bytes())
    assert stats["masks_by_tier"] == {"T2": 1}
    assert stats["variants"] == 2
    disagreement = stats["permission_disagreement_b2_b3"]
    assert disagreement["overall"] == {"different": 0, "regions": 1, "rate": 0.0}
    assert disagreement["by_group"]["Tail"]["by_condition"]["D"]["by_label"]["road"] == {
        "different": 0, "regions": 1, "rate": 0.0,
    }
    (out / raw["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        audit_shared(args)
