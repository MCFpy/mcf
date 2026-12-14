[![PyPI Downloads](https://static.pepy.tech/badge/mcf)](https://pepy.tech/projects/mcf)
![PyPI Downloads](https://img.shields.io/pypi/dm/mcf)

# mcf – Modified Causal Forest in Python

**mcf** is a Python package implementing the Modified Causal Forest (MCF) methodology introduced by Lechner (2018) for estimating heterogeneous causal effects.

It provides a flexible framework for causal machine learning with support for binary and multiple treatments in both experimental and observational data settings.

In addition to treatment effect estimation, **mcf** enables data-driven policy learning through optimal treatment allocation rules based on estimated potential outcomes.

---

## Documentation and Maintenance

- Documentation and website: https://mcfpy.github.io/mcf/#/
- Bug tracker: https://github.com/mcfpy/mcf/issues

---

## Python versions and parallel processing

MCF 0.12.0 supports CPython 3.12 through 3.15. We recommend Python 3.14.
On an Intel Mac, use the conda-forge instructions below.

- **Python 3.15** uses Joblib for parallel work. Ray 2.61.0 has no CPython 3.15
  wheel. Install MCF with `python -m pip install mcf`.
- **Python 3.14** uses Joblib with the standard installation. Where a Ray wheel is available, run
  `python -m pip install "mcf[ray]"` in a Python 3.14 environment. This installs
  Ray 2.61.0. To request this backend explicitly, set `_int_mp_backend='ray'`.
- **Python 3.12 and 3.13** retain the previous installation settings. On 3.12 MCF
  installs Ray 2.59.0. On 3.13 it installs Ray 2.59.0 on non-Windows platforms.
  The standard Windows installation on 3.13 uses Joblib.

### Platform testing

- **Linux x86-64.** The CPU test suite ran on Python 3.12 through 3.15. The
  installed wheel passed 103 tests on both 3.14 and 3.15, and a separate check
  exercised forest training and prediction with two Joblib workers. Two CUDA
  tests were skipped on each version because the test machine had no GPU.
- **Windows x64.** Prebuilt dependencies resolved for Python 3.14 and 3.15,
  including the optional Ray extra on 3.14. Native Windows testing is pending.
- **Apple Silicon (M-series).** Prebuilt dependencies resolved for macOS 14 on
  Python 3.14 and 3.15, including the Ray extra on 3.14. The pinned PyTorch
  wheels require macOS 14 or later. Native Apple Silicon testing is pending.

### Intel Macs (macOS 14 and 15)

PyPI lacks Intel Mac wheels for the Numba and PyTorch versions required by
MCF 0.12.0. Conda-forge supplies both. The complete CPU dependency set resolved
for Intel macOS 14 and 15 with Python 3.14 and 3.15. Native Intel Mac testing
is pending.

For the recommended Python 3.14 setup, open a terminal with conda available.
These commands create a dedicated environment with Joblib for parallel work.

```sh
conda create -n mcf-intel --override-channels -c conda-forge \
  python=3.14 pip numba=0.68.0 pytorch=2.14.1 numpy=2.5.3 pandas=3.0.6 \
  scipy=1.18.1 scikit-learn=1.9.1 statsmodels=0.15.0 matplotlib=3.11.2 \
  seaborn=0.13.2 sympy=1.14.0 fpdf2=2.8.9 joblib=1.6.0 psutil=7.2.2
conda activate mcf-intel
python -m pip install "mcf==0.12.0"
python -m pip check
```

To install from a downloaded release wheel, use
`python -m pip install ./mcf-0.12.0-py3-none-any.whl` for the install step
from the directory containing the wheel.

---

## Main Features

The **mcf** package provides two core components for causal machine learning:

### Modified Causal Forest

The `ModifiedCausalForest` class implements a flexible tree-based framework for estimating heterogeneous treatment effects. It supports:

- Estimation of and inference for individualized treatment effects (IATEs) and aggregates as the (group) average treatment effects (GATEs, ATEs)
- Binary and multiple treatment settings
- Experimental and observational data
- Flexible covariate specification (ordered and unordered variables)

The object-oriented design provides a unified workflow for model training, prediction, and extraction of causal estimates.

---

### Optimal Policy Learning

The `OptimalPolicy` class enables data-driven treatment assignment by learning decision rules that maximize a reward function. It provides:

- Learning of optimal treatment allocation rules
- Policy evaluation on training and test data
- Support for multiple treatment alternatives and policy constraints

This allows translation of policy scores into actionable decision rules for optimal policy design.

---

## Citation

The implementation builds on the following literature:

- Lechner (2019): *Modified Causal Forests for Estimating Heterogeneous Causal Effects*. arXiv:1812.09487.

```bibtex
@misc{lechner2019modifiedcausalforest,
  title        = {Modified Causal Forests for Estimating Heterogeneous Causal Effects},
  author       = {Michael Lechner},
  year         = {2019},
  eprint       = {1812.09487},
  archivePrefix = {arXiv},
  primaryClass = {econ.EM},
  url          = {https://arxiv.org/abs/1812.09487}
}
```

### Methodology and applications

- **Methodology.** Michael Lechner and Jana Mareckova (2024, revised 2025). *Comprehensive Causal Machine Learning*. [arXiv:2405.10198](https://arxiv.org/abs/2405.10198).
- **Treatment-effect estimation.** Hugo Bodory, Hannah Busshoff and Michael Lechner (2022). *High Resolution Treatment Effects Estimation: Uncovering Effect Heterogeneities with the Modified Causal Forest*. Entropy, 24(8), article 1039. [DOI](https://doi.org/10.3390/e24081039).
- **Optimal policy learning.** Hugo Bodory, Federica Mascolo and Michael Lechner (2024). *Enabling Decision Making with the Modified Causal Forest: Policy Trees for Treatment Assignment*. Algorithms, 17(7), article 318. [DOI](https://doi.org/10.3390/a17070318).

---

## License

This project is distributed under the MIT License.
