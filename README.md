# Select by Cross-Validation, Certify by PAC-Bayes

Code for the Statistical Learning Theory final project (Arizona State University, Fall 2026):
**"Select by Cross-Validation, Certify by PAC-Bayes: Validation-Free Generalization Certificates for Random-Feature Classifiers"** by Meet Babubhai Patel.

## The idea

Cross-validation (CV) chooses good hyperparameters using all the data but gives no guarantee on the error of the deployed model. A hold-out set gives a guarantee but leaves less data for training. **CV-PB** does both with the same data: it selects the model by CV, then certifies it with a PAC-Bayes bound. This is valid because a PAC-Bayes bound holds simultaneously for every posterior, so the posterior can be chosen by any rule, including CV.

For random-feature linear classifiers with Gaussian posteriors, the stochastic error, the KL divergence and the bound are all computed in closed form, without sampling.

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
python pbselect.py   # runs all experiments (about 2-3 minutes on a laptop CPU), writes results/results.json
python analyze.py    # makes the figures and the LaTeX results table in results/
```

All datasets ship with scikit-learn (Breast cancer, Digits, Wine, and a synthetic `make_classification` task), so nothing needs to be downloaded. Seeds are fixed, so the numbers match the report exactly.

## Files

| File | Contents |
| --- | --- |
| `pbselect.py` | Method and experiments: random ReLU features, ridge path, closed-form PAC-Bayes certificates (zero-mean and data-dependent priors with union bound), margin derandomization, CV-PB, PB-Select, hold-out, Rademacher and VC baselines |
| `analyze.py` | Summary statistics, figures and the main results table |
| `figures/` | The five figures used in the report |

## Key references

- M. Seeger (2002); A. Maurer (2004): the PAC-Bayes-kl bound used here.
- J. Langford and J. Shawe-Taylor (2002), *PAC-Bayes & margins*.
- E. Parrado-Hernández et al. (2012), *PAC-Bayes bounds with data dependent priors*.
- G. K. Dziugaite and D. M. Roy (2017), *Computing nonvacuous generalization bounds for deep (stochastic) neural networks*.
- A. Rahimi and B. Recht (2007); Y. Cho and L. K. Saul (2009): random features and the arc-cosine (ReLU) kernel.

The full reference list is in the report.

## License

MIT
