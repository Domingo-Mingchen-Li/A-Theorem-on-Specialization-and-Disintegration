# Guide to the calculations

The analytical arguments are collected in [the manuscript](../A%20Theorem%20on%20Specialization%20and%20Disintegration.pdf). Each part defines its own economic experiment. In particular, Part II values a relaxation of a constraint, whereas Parts III and IV allow the equilibrium price path to change. A location can lose from a release when prices move against it.

## Computer-assisted steps

Run `python reproduce.py --exact` from `Supplementary-Materials/`. The flag selects two interval routines. It does not denote symbolic verification of the manuscript. Either routine stops on a failed assertion.

1. **Part V, fixed aggregate stock.** [certificate.py](verification/benchmark/certificate.py) uses 32-digit decimal arithmetic with widened endpoints. For the two specified integration costs 1.05 and 1.40, inspect the positive margins for the increasing, concave and decreasing ranges in the [log](results/benchmark/certificate.txt). The manuscript handles the remaining ranges analytically. The log also gives sufficient inequalities for the unit-elastic case. These checks apply to the stated restrictions and parameters.
2. **IV.4, opposite rankings.** [verify.py](verification/locations/verify.py) uses integers and rational arithmetic to validate brackets and enclose welfare changes. Each integer in the [output](results/locations/verify.txt) represents one ten-thousandth of a log percentage point. For size 0.1 the upper bound for M is 1207 and the lower bound for H is 1253. For size 2.5 the upper bound for H is 409 and the lower bound for M is 814. Monotonicity of the exponential transfers the strict comparisons to consumption equivalents.

## Numerical checks

Pass one of the group names below to `python reproduce.py --group`. Each group runs in a temporary directory. See [reproduce.py](reproduce.py) for execution order. Each link in the last column opens a representative output. Other outputs appear alongside it.

| Group | Sources and question | Output |
| --- | --- | --- |
| static | [I](verification/static) · Compare sectoral displacement with volume and level distances under different normalizations. | [Grid](results/static/grid16.csv) |
| allocation | [II](verification/allocation) · Compare finite horizons, delays and residuals. | [96 dates](results/allocation/delay96.csv) and [192 dates](results/allocation/delay192.csv) |
| network | [III](verification/network) · Recompute market clearing, heterogeneous cases and time to recovery under different targets. | [Audit](results/network/audit.txt) and [recovery measures](results/network/clocks.csv) |
| locations | [IV](verification/locations) · Solve the two examples and vary relative sizes. | [Three locations](results/locations/trios.csv) and [size sweep](results/locations/size.csv) |
| benchmark | [V](verification/benchmark) · Evaluate the fixed-stock schedules and CES cases. | [Schedules](results/benchmark/benchmark.csv) and [CES](results/benchmark/ces.csv) |

Floating-point calculations illustrate the results and check selected cases. A finite grid cannot establish a global shape. Compare residuals and rankings across machines, allowing for rounding and differing PDF timestamps. The tests inspect the bundled outputs in `results/` and do not rerun the solvers.

## Where the conclusions can fail

- **II.6 and II.10** examine heterogeneous installation costs and restrictions on replacement. Check that the proposed reallocation is feasible before using the welfare bound.
- **III.7** shows how endogenous prices can change the sign of a local welfare effect. The reference path matters for both welfare and output.
- **IV.4** holds inherited shares fixed while changing relative sizes. The sufficient conditions in IV.2, IV.3 and IV.5 address distinct comparisons.
- **Part V** imposes additional restrictions for strict unimodality. A positive interior maximum alone leaves open the number of local peaks.

## Building the manuscript

Start in `Supplementary-Materials/` for all reproduction commands, including the command on page 3 of the PDF. With TeX Live installed, run the following commands to generate `manuscript/Theorem.pdf` locally.

```sh
cd manuscript
pdflatex -halt-on-error Theorem.tex
pdflatex -halt-on-error Theorem.tex
```
