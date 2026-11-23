"""通用切片拆分：尾部留验证集（供 1B 语料用）。

    python -X utf8 _split12.py data/pretrain12/slice256.bin 40000
"""
import os
import sys

REC = 256 * 2  # 256 个 uint16


def main():
    src = sys.argv[1]
    n_valid = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    size = os.path.getsize(src)
    assert size % REC == 0, size
    total = size // REC
    n_valid = min(n_valid, total // 10)
    n_train = total - n_valid
    out_dir = os.path.dirname(src)
    train = os.path.join(out_dir, "train.bin")
    valid = os.path.join(out_dir, "valid.bin")
    with open(src, "rb") as fh, open(train, "wb") as ft:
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
    os.remove(src)


if __name__ == "__main__":
    main()
