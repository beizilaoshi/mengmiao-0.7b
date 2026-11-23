"""把 stage7 切片尾部留成验证集：train.bin / valid.bin。

    python -X utf8 _split11.py 8000
"""
import os
import shutil
import sys

SRC = "data/pretrain11/slice256.bin"
REC = 256 * 2  # 256 个 uint16


def main():
    n_valid = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    size = os.path.getsize(SRC)
    assert size % REC == 0, size
    total = size // REC
    n_valid = min(n_valid, total // 10)
    n_train = total - n_valid
    out_dir = os.path.dirname(SRC)
    train = os.path.join(out_dir, "train.bin")
    valid = os.path.join(out_dir, "valid.bin")
    with open(SRC, "rb") as fh, open(train, "wb") as ft:
        left = n_train * REC
        while left > 0:
            chunk = fh.read(min(left, 1 << 24))
            if not chunk:
                break
            ft.write(chunk)
            left -= len(chunk)
        with open(valid, "wb") as fv:
            while True:
                chunk = fh.read(1 << 24)
                if not chunk:
                    break
                fv.write(chunk)
    print(f"total {total} slices -> train {n_train} valid {n_valid}")
    os.remove(SRC)


if __name__ == "__main__":
    main()
