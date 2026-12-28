# FlowNet training record

This page documents how the weights shipped in
`src/mlfluiddynamics/data/flownet.npz` were produced. The machine-readable
counterpart is [`flownet_training.json`](flownet_training.json), which
`examples/train_flownet.py` rewrites on every run.

**Reproducibility check.** Re-running `python examples/train_flownet.py` from
the repository state in which these weights were committed produced a file with
the identical SHA-256 checksum (`d4e0dad7…58d2c1`, full value in the JSON) in two
independent runs on the same platform. Training uses
NumPy only and is seeded, so identical results are expected on comparable
setups; different BLAS libraries or CPU architectures can change floating-point
rounding and therefore the weights in the last digits.

## What the network does

FlowNet is a classifier plus parameter guesser. It is a pre-selection and
initialisation aid; the final decision, the parameters and their uncertainties
always come from the least-squares fit and BIC ranking (see
[architecture.md](architecture.md)).

## Training data

All data are synthetic, generated on the fly by `FlowNet._dataset` from the
analytical case library. No measured data are used.

| Item | Value |
|---|---|
| Classes | 10 (`couette`, `poiseuille_plane`, `couette_poiseuille`, `hagen_poiseuille`, `stokes_first`, `stokes_second`, `blasius`, `womersley`, `laplace_dirichlet`, `power_law`) |
| Profiles per class | 10 000 (100 000 in total) |
| Parameters | drawn uniformly from `_WIDE_RANGES` in `nn.py` (wider than the benchmark ranges in `FlowCase.sample_ranges`); for classes not listed there, from `sample_ranges`. Couette–Poiseuille parameters additionally get a random sign |
| Measurement points | integer uniform in 12 … 79 per profile |
| Point positions | both domain ends plus uniformly scattered interior points (`random_x=True`) |
| Noise | Gaussian, standard deviation = `s · peak |u|` with `s` uniform in [0, 0.06] per profile |
| Input features | profile interpolated to 64 equidistant points on the normalised coordinate, scaled to unit peak, then standardised with the training-split mean/std |
| Targets | class index; for the parameter head the true parameters in the normalised fit space (amplitudes divided by the peak) |
| Split | random 85 % train / 15 % validation (15 000 validation profiles) |

Widened training ranges (`_WIDE_RANGES`):

| Class | Ranges |
|---|---|
| `couette_poiseuille` | (0.3, 4.0), (0.3, 4.0), random sign |
| `stokes_first` | (0.5, 3.0), (0.04, 1.2) |
| `stokes_second` | (0.5, 3.0), (0.05, 1.0), (−π, π) |
| `power_law` | (0.5, 3.0), (0.05, 0.9) |
| `blasius` | (0.5, 3.0), (0.2, 1.5) |
| `womersley` | (0.5, 3.0), (2.5, 9.5), (−1.6, 1.6) |

## Architecture

Multilayer perceptron, pure NumPy.

| Layer | Shape |
|---|---|
| Input | 64 |
| Hidden 1 (ReLU) | 64 → 128 |
| Hidden 2 (ReLU) | 128 → 64 |
| Output | 64 → 28 = 10 class logits (softmax) + 18 parameter outputs |

Total: **18 396 trainable parameters**. The 18 parameter outputs are the slots
of all ten classes (1+1+2+1+2+3+2+3+1+2). Initialisation: He normal, zero biases.

## Optimisation

| Item | Value |
|---|---|
| Loss | cross-entropy (class head) + masked mean-squared error (parameter head, only the slots of the true class, weight `reg_weight = 1.0`) + L2 weight decay `1e-5` on the weight matrices |
| Optimiser | Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8), hand-written in `nn.py` |
| Learning rate | 2e-3, cosine decay to ≈0 over 100 epochs |
| Batch size | 128 |
| Epochs | 100 (`patience=100`, so early stopping is effectively off); the weights of the epoch with the lowest validation loss are kept |
| Training time | about 200 s on a CPU (single process) |

## Seeds

| Purpose | Seed |
|---|---|
| Data generation, train/validation split, weight initialisation, batch order | `0` (one `numpy.random.default_rng(0)` stream) |
| Accuracy-vs-noise evaluation on fresh data | `12345` |

## Results (synthetic, in-distribution)

Validation split (15 000 profiles): accuracy **96.0 %**, validation loss 0.225.

Fresh synthetic data, 100 profiles per class, wide training ranges
(`FlowNet.accuracy_vs_noise`):

| Noise | Top-1 | Top-3 |
|---:|---:|---:|
| 0 % | 99.3 % | 100 % |
| 1 % | 99.1 % | 100 % |
| 3 % | 95.9 % | 100 % |
| 5 % | 92.6 % | 99.8 % |

The confusion matrix and per-class parameter errors are printed by the training
script; the confusion matrix is stored in the JSON. The most frequent confusions
are Couette–Poiseuille ↔ Blasius, Stokes first ↔ second problem, and
Hagen–Poiseuille ↔ Womersley (low Womersley number).

## Limits of these numbers

- They are measured on synthetic data from the same generator as the training
  data. They say nothing about real measurements, other noise models, correlated
  noise, or profiles outside the library.
- The validation split also served for choosing the stored epoch, so it is not an
  entirely untouched test set; the fresh-data evaluation (seed 12345) is.
- The hyper-parameters (hidden sizes, grid size, noise range, epochs) were chosen
  during development by comparing variants; that selection process is not
  recorded in the repository.

## Reproduce

```bash
python -m pip install -e .
python examples/train_flownet.py   # overwrites the shipped weights and docs/flownet_training.json
```

Compare the printed or stored checksum (`weights_sha256`) with the one in the
JSON file; see the note on floating-point differences above. Run
`python -m pytest -q` afterwards to confirm the package still passes its tests.
