"""Build data/splits_<dataset>_test_half.pt from the Hugging Face parquet mirror
of CIFAR (uoft-cs/cifar10, uoft-cs/cifar100), the same tensors data.py would
build from the torchvision download. The caller verifies the result: the
fault-free held-out accuracy P0 must equal the value recorded by the main
study, otherwise the cache is deleted and torchvision downloads the original.

    python scripts/prepare_data.py cifar100 data
"""
import io
import os
import sys

import numpy as np
import torch

from eccmarl.data import norm_stats


def main(dataset: str, data_dir: str) -> None:
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    from PIL import Image

    repo = {"cifar10": "uoft-cs/cifar10", "cifar100": "uoft-cs/cifar100"}[dataset]
    path = snapshot_download(repo, repo_type="dataset", allow_patterns=["*test*.parquet"])
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.endswith(".parquet"))
    tab = pq.read_table(files[0]) if len(files) == 1 else \
        __import__("pyarrow").concat_tables([pq.read_table(f) for f in files])
    cols = tab.column_names
    img_col = "img" if "img" in cols else cols[0]
    lab_col = "fine_label" if "fine_label" in cols else "label"
    imgs, labs = tab.column(img_col).to_pylist(), tab.column(lab_col).to_pylist()
    assert len(imgs) == 10_000, len(imgs)
    mean, std = norm_stats(dataset)
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    xs = []
    for d in imgs:
        a = np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB"), dtype=np.uint8)
        x = torch.from_numpy(a).permute(2, 0, 1).float().div(255.0)    # == ToTensor
        xs.append((x - m) / s)                                           # == Normalize
    X = torch.stack(xs)
    Y = torch.tensor(labs, dtype=torch.long)
    os.makedirs(data_dir, exist_ok=True)
    out = os.path.join(data_dir, f"splits_{dataset}_test_half.pt")
    torch.save({"pool": (X[:5000], Y[:5000]), "heldout": (X[5000:], Y[5000:])}, out)
    print("wrote", out, tuple(X.shape))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
