import io
import tarfile

import numpy as np
from PIL import Image
from rasterio.io import MemoryFile

from ufuk import train_sentinel
from ufuk.train_sentinel import convert, crop_boxes, read_aabb, read_truth


def test_annotation_formats():
    for text in (
        "2\n0 10 20 30 40 20 30\n1 5 6 7 8 6 7",
        "2\n0 || 10 || 20 || 30 || 40\n1||5||6||7||8",
    ):
        assert read_aabb(text).tolist() == [[10, 20, 30, 40], [5, 6, 7, 8]]
    assert read_aabb("0").shape == (0, 4)


def test_boxes_move_with_the_crop():
    boxes = np.array([[100, 100, 120, 140], [0, 0, 20, 20], [45, 200, 65, 220]], dtype=float)
    assert crop_boxes(boxes, 50, 50).tolist() == [[50, 50, 70, 90], [0, 150, 15, 170]]


def tif(values):
    with MemoryFile() as memory:
        shape = dict(height=values.shape[0], width=values.shape[1], count=1, dtype="float32")
        with memory.open(driver="GTiff", **shape) as out:
            out.write(values.astype("float32"), 1)
        return memory.read()


def test_piece_becomes_yolo_files(tmp_path, monkeypatch):
    monkeypatch.setattr(train_sentinel, "OSSDD_DIR", tmp_path)
    for folder in ("images", "labels"):
        (tmp_path / folder / "train").mkdir(parents=True)
    values = np.random.default_rng(0).rayleigh(50, (700, 700))
    values[340:350, 340:360] = 3000
    files = {"a.vv.tif": tif(values), "a.vh.tif": tif(values), "a.mask.tif": b"x"}
    files["a.aabb.txt"] = b"1\n0 340 340 360 350 350 345"
    with tarfile.open(tmp_path / "p.tar", "w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

    convert(tmp_path / "p.tar", "train")
    for band in ("vv", "vh"):
        image = np.asarray(Image.open(tmp_path / "images" / "train" / f"a-{band}.png"))
        x1, y1, x2, y2 = read_truth(tmp_path / f"images/train/a-{band}.png")[0].round().astype(int)
        assert image.shape == (512, 512)
        assert (image[y1:y2, x1:x2] == 255).all()
