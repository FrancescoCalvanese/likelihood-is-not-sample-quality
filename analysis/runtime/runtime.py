"""Wall-clock cost of the local-entropy proxies vs the energy itself."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
rows = []

# Proteins: Potts energy vs CDE (adabmDCA parameters, GPU)
sys.path.insert(0, str(ROOT / "replication/beta_lactamase_dca"))
import protein_analysis as pa  # noqa: E402
paths = pa.PackagePaths()
params, dev = pa.load_potts_model(paths, "cuda")
seqs = pd.read_csv(paths.natural_cache)["seq"].tolist()
for name, fn in (("Potts energy E", pa.score_energy), ("CDE S_loc", pa.score_conditional_entropy)):
    fn(seqs[:256], params, dev); torch.cuda.synchronize()
    t = time.time(); fn(seqs, params, dev); torch.cuda.synchronize(); dt = time.time() - t
    rows.append({"model": "Potts/DCA (L=222, q=21), GPU", "quantity": name, "ms per sample": 1000 * dt / len(seqs)})

# Images: JPEG size (CPU)
sys.path.insert(0, str(ROOT / "replication/cifar10_ddpm"))
from aaai_analysis_utils import batch_jpeg_bits  # noqa: E402
imgs = torch.load(ROOT / "replication/cifar10_ddpm/data/cifar10_reference/images.pt", weights_only=True)[:2000]
t = time.time(); batch_jpeg_bits(imgs); dt = time.time() - t
rows.append({"model": "CIFAR-10 32x32, CPU", "quantity": "JPEG size S_loc", "ms per sample": 1000 * dt / len(imgs)})
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).with_name("runtime.csv"), index=False)
print(out.round(3).to_string())
