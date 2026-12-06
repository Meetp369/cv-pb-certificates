# Select by Cross-Validation, Certify by PAC-Bayes

[![tests](https://github.com/Meetp369/cv-pb-certificates/actions/workflows/tests.yml/badge.svg)](https://github.com/Meetp369/cv-pb-certificates/actions/workflows/tests.yml)

Code for the Statistical Learning Theory final project (Arizona State University, Fall 2026):
**"Select by Cross-Validation, Certify by PAC-Bayes: Validation-Free Generalization Certificates for Random-Feature Classifiers"** by Meet Babubhai Patel and Hetansh Jigarbhai Patel.

## The idea

Cross-validation (CV) chooses good hyperparameters using all the data but gives no guarantee on the error of the deployed model. A hold-out set gives a guarantee but leaves less data for training. **CV-PB** does both with the same data: it selects the model by CV, then certifies it with a PAC-Bayes bound. This is valid because a PAC-Bayes bound holds simultaneously for every posterior, so the posterior can be chosen by any rule, including CV.

For random-feature linear classifiers with Gaussian posteriors, the stochastic error, the KL divergence, and the bound are all computed in closed form, without sampling.

## Main results (280 runs: 4 datasets, n = 50 to 400, 20 repeats)

- CV-PB deploys the most accurate classifier in all 14 settings: 25% lower test error than the hold-out protocol on average, and within 0.9 points of an oracle.
- Its PAC-Bayes certificates for the Gibbs (randomized) classifier are non-vacuous everywhere (0.37 to 0.82) and 2.7 to 3.8 times tighter than a Rademacher margin bound. VC bounds are infinite.
- The hold-out test-set bound is tighter, but it certifies a less accurate model. The methods trace an accuracy versus certificate trade-off.
- Selecting by the bound itself (PB-Select) over-regularizes.
- Certifying the deterministic classifier remains hard (0.68 to 1.00).

![Accuracy versus certificate trade-off](figures/fig1_tradeoff.png)

## Reproduce

```bash
pip install -r requirements.txt
python pbselect.py   # full experiment grid from the report (about 2-3 minutes), writes results/results.json
python analyze.py    # makes the figures and the LaTeX results table in results/
```

All datasets ship with scikit-learn (Breast cancer, Digits, Wine, and a synthetic `make_classification` task), so nothing needs to be downloaded. Seeds are fixed, so the numbers match the report exactly.

### Quick runs

```bash
python pbselect.py --reps 3 --sizes 50 100            # fewer repetitions and sizes
python pbselect.py --datasets breast wine             # a subset of datasets (matched by name)
python pbselect.py --reps 1 --sizes 50 --datasets wine --out smoke.json
```

`python pbselect.py --help` lists all options. `analyze.py` expects the full default run.

### Demo notebook

`demo.ipynb` walks through CV-PB on a single split of the Breast cancer data: ridge path, CV choice, certificate on the same data, and comparison with hold-out.

## Tests

```bash
pip install pytest
pytest -q
```

The tests in `tests/test_bounds.py` check each closed-form quantity against an independent computation: the Gibbs risk against Monte Carlo sampling, the Gaussian KL against the general multivariate formula, the kl-inverse against its defining equation and Pinsker's inequality, the margin-derandomisation inequality, and the kernel-form ridge path against the direct solution. GitHub Actions runs them, plus a quick smoke run of the experiments, on every push.

## Files

| File | Contents |
| --- | --- |
| `pbselect.py` | Method and experiments: random ReLU features, ridge path, closed-form PAC-Bayes certificates (zero-mean and data-dependent priors with union bound), margin derandomization, CV-PB, PB-Select, hold-out, Rademacher and VC baselines |
| `analyze.py` | Summary statistics, figures and the main results table |
| `demo.ipynb` | Step-by-step walkthrough on one dataset |
| `tests/test_bounds.py` | Unit tests for the PAC-Bayes computations |
| `.github/workflows/tests.yml` | Continuous integration: tests and a smoke run on every push |
| `figures/` | The five figures used in the report |

## Key references

- M. Seeger (2002); A. Maurer (2004): the PAC-Bayes-kl bound used here.
- J. Langford and J. Shawe-Taylor (2002), *PAC-Bayes & margins*.
- E. Parrado-Hernández et al. (2012), *PAC-Bayes bounds with data-dependent priors*.
- G. K. Dziugaite and D. M. Roy (2017), *Computing nonvacuous generalization bounds for deep (stochastic) neural networks*.
- A. Rahimi and B. Recht (2007); Y. Cho and L. K. Saul (2009): random features and the arc-cosine (ReLU) kernel.

The full reference list is in the report.

## Contributors

- Meet Babubhai Patel
- Hetansh Jigarbhai Patel

## License

MIT
