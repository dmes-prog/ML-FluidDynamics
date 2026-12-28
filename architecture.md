# Architecture and design notes

## Main pipeline

```mermaid
flowchart TD
    A[Measured positions and velocities] --> B[Input validation and normalisation]
    B --> C{FlowNet enabled?}
    C -->|Yes| D[Candidate shortlist and parameter initialisation]
    C -->|No| E[All selected analytical cases]
    D --> F[Bounded physical parameter fitting]
    E --> F
    F --> G[BIC and fit metrics]
    G --> H[Ranking / decision]
    H --> I[Residual diagnostics]
    H --> J[Optional unknown-flow screening]
    H --> K[Derived quantities and uncertainty]
    H --> L[Suggested additional measurement positions]
```

## Responsibilities

| Module | Responsibility |
|---|---|
| `cases.py` | Analytical profile families and model metadata |
| `fitting.py` | Parameter fitting, ranking, fit metrics |
| `nn.py` | NumPy FlowNet inference and training implementation (training record: [flownet_training.md](flownet_training.md)) |
| `decision.py` | Ambiguity-aware decisions and suggested measurement positions |
| `diagnostics.py` | Residual summaries and warnings |
| `unknown.py` | Screening for profiles inadequately described by the candidate library |
| `evaluation.py` | Derived quantities and uncertainty propagation |
| `validation.py` | Input and measurement quality checks |
| `io.py` / `cli.py` | Data input/output and command-line interface |
| `pinn.py` | Physics-constrained least-squares estimator and optional experimental PyTorch backend |

## Design principle

FlowNet is an optional accelerator and initialiser. The physical fitting stage
remains responsible for refining candidate parameters. This keeps the final
reported profile tied to the analytical model implementation rather than to an
uninterpretable network output alone.

The BIC ranking is conditional on the supplied candidate set. Residual diagnostics
and the unknown-flow detector provide additional screening, but they do not
guarantee that a candidate is physically adequate.

## Optional components

- The core package depends on NumPy and SciPy.
- The scikit-learn classifier is optional.
- Matplotlib is only needed for plotting.
- PyTorch is only needed for the experimental `backend="torch"` PINN path.
- The standard pretrained FlowNet inference path uses the included NumPy
  implementation and weights.
