"""Train FlowNet on synthetic data and store the weights shipped with the package.

    python examples/train_flownet.py            # ~2 min, writes src/mlfluiddynamics/data/flownet.npz
"""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from mlfluiddynamics.nn import PRETRAINED_PATH, FlowNet

t0 = time.time()
# The configuration below produced the weights shipped with the package.
# Everything not listed here uses the defaults of FlowNet.fit(): batch_size=128, lr=2e-3,
# l2=1e-5, reg_weight=1.0, val_fraction=0.15. Documented in docs/flownet_training.md.
SEED = 0
CONFIG = dict(n_per_case=10000, epochs=100, patience=100, max_noise=0.06, cosine=True)
net = FlowNet(seed=SEED, hidden=(128, 64), grid_size=64).fit(verbose=True, **CONFIG)
print(f"\ntrained in {time.time() - t0:.0f} s, {net.n_parameters} parameters, "
      f"validation accuracy {net.metrics_['val_accuracy']:.1%}")

print("\nconfusion matrix on the validation split (rows: true, columns: predicted)")
names = net.case_names
print(" " * 20 + " ".join(f"{i:>4}" for i in range(len(names))))
for i, row in enumerate(net.metrics_["confusion"]):
    print(f"{i} {names[i]:<17} " + " ".join(f"{c:>4}" for c in row))

print("\nparameter head: mean absolute error on the validation split, in units of each parameter's std")
for name, errs in net.metrics_["param_error_std_units"].items():
    print(f"  {name:<20} " + "  ".join(f"{e:.3f}" for e in errs))

print("\naccuracy on fresh data vs. noise level")
for noise, acc in net.accuracy_vs_noise().items():
    print(f"  noise {noise:>5.1%}: top-1 {acc['top1']:.1%}   top-3 {acc['top3']:.1%}")

PRETRAINED_PATH.parent.mkdir(exist_ok=True)
net.save(PRETRAINED_PATH)
print(f"\nweights written to {PRETRAINED_PATH} ({PRETRAINED_PATH.stat().st_size / 1024:.0f} kB)")

# Training record next to the documentation: configuration, seeds, metrics, checksum.
record = {
    "weights_file": PRETRAINED_PATH.name,
    "weights_sha256": hashlib.sha256(PRETRAINED_PATH.read_bytes()).hexdigest(),
    "seed": SEED,
    "accuracy_vs_noise_seed": 12345,
    "case_names": net.case_names,
    "hidden": list(net.hidden),
    "grid_size": net.grid_size,
    "n_parameters": net.n_parameters,
    "fit_arguments": {**CONFIG, "batch_size": 128, "lr": 2e-3, "l2": 1e-5,
                      "reg_weight": 1.0, "val_fraction": 0.15},
    "metrics": {"val_accuracy": net.metrics_["val_accuracy"], "val_loss": net.metrics_["val_loss"],
                "epochs_run": net.metrics_["epochs"], "confusion": net.metrics_["confusion"]},
    "accuracy_vs_noise": {f"{k:g}": v for k, v in net.accuracy_vs_noise().items()},
    "training_seconds": round(time.time() - t0),
    "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
    "platform": platform.platform(),
}
record_path = Path(__file__).resolve().parents[1] / "docs" / "flownet_training.json"
record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
print(f"training record written to {record_path}")
np.set_printoptions()
