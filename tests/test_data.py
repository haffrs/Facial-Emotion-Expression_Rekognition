import json

import numpy as np
import pytest

from src.data import (DatasetFormatError, build_dataset_info, build_split_record, detect_format, get_split_arrays,
                      load_fer2013, make_split, validate_split)
from tests.conftest import write_csv_dataset


def test_folder_loader_maps_by_name_not_alphabet(cfg):
    train, test, fmt = load_fer2013(cfg)
    assert fmt == "folder"
    for src in (train, test):
        for i in range(0, len(src), 7):
            parent = src.paths[i].parent.name
            expected = {"angry": 0, "disgust": 1, "fear": 2, "happy": 3, "sad": 4, "surprise": 5, "neutral": 6}[parent]
            assert src.labels[i] == expected
    # 'sad' (alfabet ke-6) harus berlabel 4, 'neutral' berlabel 6
    assert {p.parent.name: l for p, l in zip(train.paths, train.labels)}["sad"] == 4
    assert {p.parent.name: l for p, l in zip(train.paths, train.labels)}["neutral"] == 6


def test_image_is_grayscale_48(cfg):
    train, _, _ = load_fer2013(cfg)
    img = train.get_image(0)
    assert img.shape == (48, 48) and img.dtype == np.uint8


def test_csv_loader_and_label_consistency(cfg, tmp_path):
    csv_dir = tmp_path / "csvds"
    csv_dir.mkdir()
    write_csv_dataset(csv_dir / "fer2013.csv")
    cfg["paths"]["raw_dataset"] = str(csv_dir)
    train, test, fmt = load_fer2013(cfg)
    assert fmt == "csv"
    assert len(train) == 70 and len(test) == 7 * 6            # Public+Private = test resmi
    assert set(np.unique(train.labels)) == set(range(7))
    assert train.get_image(0).shape == (48, 48)


def test_informative_errors(cfg, tmp_path):
    empty = tmp_path / "kosong"
    empty.mkdir()
    cfg["paths"]["raw_dataset"] = str(empty)
    with pytest.raises(DatasetFormatError, match="Format yang didukung"):
        load_fer2013(cfg)
    cfg["paths"]["raw_dataset"] = str(tmp_path / "tidak_ada")
    with pytest.raises(DatasetFormatError, match="paths.raw_dataset"):
        load_fer2013(cfg)


def test_unknown_class_folder_error(cfg, tmp_path):
    root = tmp_path / "bad"
    for s in ("train", "test"):
        (root / s / "joy_of_cooking").mkdir(parents=True)
    cfg["paths"]["raw_dataset"] = str(root)
    with pytest.raises(DatasetFormatError, match="folder_aliases"):
        load_fer2013(cfg)


def test_split_stratified_reproducible_no_leakage(cfg):
    train, test, fmt = load_fer2013(cfg)
    a = make_split(train.labels, 0.1, 42)
    b = make_split(train.labels, 0.1, 42)
    c = make_split(train.labels, 0.1, 7)
    assert np.array_equal(a["val"], b["val"]) and not np.array_equal(a["val"], c["val"])
    assert not set(a["train"]) & set(a["val"])
    assert len(a["train"]) + len(a["val"]) == len(train)
    for k in range(7):  # semua kelas ada di val
        assert (train.labels[a["val"]] == k).any()


def test_split_record_keeps_official_test_and_validates(cfg):
    train, test, fmt = load_fer2013(cfg)
    rec = build_split_record(train, test, cfg, fmt)
    sp = get_split_arrays(rec)
    assert len(sp["test"]) == len(test)
    json.dumps(rec)  # serializable
    bad = dict(rec, val_indices=rec["val_indices"] + rec["train_indices"][:1])
    with pytest.raises(ValueError, match="Kebocoran"):
        validate_split(bad, train, test)
    bad2 = dict(rec, fingerprint={"train_pool": "x", "test": rec["fingerprint"]["test"]})
    with pytest.raises(ValueError, match="fingerprint"):
        validate_split(bad2, train, test)


def test_dataset_info_counts(cfg):
    train, test, fmt = load_fer2013(cfg)
    rec = build_split_record(train, test, cfg, fmt)
    info = build_dataset_info(train, test, rec, cfg)
    assert sum(info["splits"]["test"]["per_class"]) == len(test)
    assert info["splits"]["train"]["n"] + info["splits"]["val"]["n"] == len(train)
    assert info["class_names"] == ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def test_detect_format_explicit_override(cfg, tmp_path):
    cfg["dataset"]["format"] = "weird"
    with pytest.raises(DatasetFormatError):
        detect_format(tmp_path, cfg)
