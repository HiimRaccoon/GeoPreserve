import hashlib
from pathlib import Path
import struct

import pytest
from PIL import Image

from geocera.data.inventory import LabelSource, scan_inventory


def save_jpeg(path, orientation=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", (4, 2), (0, 0, 0)).save(path, exif=exif)


def labels():
    return LabelSource([{"source_label": "Việt Nam", "display_name": "Việt Nam", "prompt_country": "Vietnam"},
                        {"source_label": "Peru", "display_name": "Peru", "prompt_country": "Peru"}])


def test_exif_rgb_dimension_and_pixel_hash(tmp_path):
    save_jpeg(tmp_path / "Việt Nam" / "ảnh 1.jpg", orientation=6)
    save_jpeg(tmp_path / "Peru" / "1.jpg")
    report = scan_inventory(tmp_path, labels())
    moved = next(row for row in report.rows if "Việt" in row["image_id"])
    assert moved["class_id"] == 1
    assert (moved["width"], moved["height"]) == (2, 4)
    assert moved["pixel_hash"] == hashlib.sha256(struct.pack(">QQ", 2, 4) + bytes(24)).hexdigest()
    assert report.labels[1]["prompt_country"] == "Vietnam"
    assert not report.errors


def test_corrupt_unknown_link_and_duplicate_reported(tmp_path):
    save_jpeg(tmp_path / "Việt Nam" / "a.jpg")
    outside = tmp_path.parent / "external-photo.jpg"
    save_jpeg(outside)
    (tmp_path / "Việt Nam" / "link.jpg").symlink_to(outside)
    save_jpeg(tmp_path / "Unknown" / "b.jpg")
    (tmp_path / "Việt Nam" / "bad.jpg").write_bytes(b"bad jpeg")
    report = scan_inventory(tmp_path, labels())
    assert {row["relative_path"] for row in report.errors} == {
        "Việt Nam/link.jpg", "Unknown/b.jpg", "Việt Nam/bad.jpg",
    }
    table = LabelSource(labels().rows, [("Việt Nam/a.jpg", "Việt Nam")] * 2)
    assert any(row["reason"] == "duplicate_image_id" for row in scan_inventory(tmp_path, table).errors)


def test_cache_reuses_identical_bytes_and_invalidates_changed_bytes(tmp_path):
    save_jpeg(tmp_path / "Peru" / "a.jpg")
    save_jpeg(tmp_path / "Việt Nam" / "a.jpg")
    before = scan_inventory(tmp_path, labels())
    save_jpeg(tmp_path / "Việt Nam" / "a.jpg", orientation=6)
    after = scan_inventory(tmp_path, labels(), before.rows)
    assert after.cache_hits == 1
    before_hashes = [row["pixel_hash"] for row in before.rows]
    after_hashes = [row["pixel_hash"] for row in after.rows]
    assert before_hashes[0] == after_hashes[0] and before_hashes[1] != after_hashes[1]


def test_directory_walk_failure_blocks_inventory(tmp_path, monkeypatch):
    def inaccessible(self, *, on_error=None, **kwargs):
        if on_error:
            on_error(PermissionError("cannot read class directory"))
        return iter(())

    monkeypatch.setattr(Path, "walk", inaccessible)
    with pytest.raises(PermissionError, match="cannot read class directory"):
        scan_inventory(tmp_path, labels())
