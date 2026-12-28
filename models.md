# Flow model catalogue

ML-FluidDynamics currently provides ten one-dimensional profile families. The equations
below are short identifiers; consult `src/mlfluiddynamics/cases.py` for the implemented
parameterisation, normalisation, and boundary conventions.

| Case identifier | Model / governing relation | Example context |
|---|---|---|
| `couette` | Linear profile, $u''=0$ | Moving-wall shear flow |
| `poiseuille_plane` | Plane pressure-driven flow, $\mu u''=-G$ | Slit channels |
| `couette_poiseuille` | Combined moving-wall and pressure-driven flow | Coating and extrusion flows |
| `hagen_poiseuille` | Axisymmetric pipe profile, $\mu(u''+u'/r)=-G$ | Laminar pipe flow |
| `stokes_first` | Transient diffusion, $u_t=\nu u_{yy}$ | Impulsively started wall |
| `stokes_second` | Oscillating-wall Stokes layer | Oscillatory shear |
| `blasius` | Similarity solution, $f'''+\tfrac12 f f''=0$ | Flat-plate boundary layer |
| `womersley` | Pulsatile axisymmetric pipe-flow solution | Oscillatory pipe flow |
| `laplace_dirichlet` | Laplace equation with Dirichlet boundary data | Harmonic profile benchmark |
| `power_law` | Empirical power-law profile, $u=U(y/R)^p$ | Approximate turbulent mean profile |

## Interpretation notes

- The `power_law` family is empirical. It should not be interpreted as a
  universal turbulent-flow law.
- Some families have limiting cases that resemble simpler models. For example,
  low-Womersley-number profiles can approach a parabolic shape.
- The model identifier is a best match within this finite library, not proof
  that the corresponding physical mechanism is uniquely established.
- The `laplace_dirichlet` case is a mathematical profile family and should not
  be read as a general multidimensional potential-flow solver.

For parameter definitions and implementation details, inspect the case
definitions and their tests in `src/mlfluiddynamics/cases.py` and `tests/test_cases.py`.
