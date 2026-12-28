from ufuk.split_ssdd import clean_split


def test_same_image_stays_only_in_test(tmp_path):
    files = {
        "train": {"a.jpg": b"1", "b.jpg": b"2", "c.jpg": b"3"},
        "valid": {"d.jpg": b"2", "e.jpg": b"4"},
        "test": {"f.jpg": b"1", "metadata.jsonl": b"x"},
    }
    for split, images in files.items():
        (tmp_path / split).mkdir()
        for name, content in images.items():
            (tmp_path / split / name).write_bytes(content)

    names = {split: [p.name for p in paths] for split, paths in clean_split(tmp_path).items()}

    assert names == {"test": ["f.jpg"], "valid": ["d.jpg", "e.jpg"], "train": ["c.jpg"]}
