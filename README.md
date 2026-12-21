# Bayesian Histogram Anomaly Detection

[![PyPI version](https://img.shields.io/pypi/v/bhad.svg)](https://pypi.org/project/bhad/)
[![Downloads](https://static.pepy.tech/badge/bhad)](https://pepy.tech/projects/bhad)
[![Tests](https://github.com/AVoss84/bayes-anomaly/actions/workflows/tests.yml/badge.svg)](https://github.com/AVoss84/bayes-anomaly/actions/workflows/tests.yml)
[![codecov](https://raw.githubusercontent.com/AVoss84/bayes-anomaly/badges/coverage-badge.svg)](https://github.com/AVoss84/bayes-anomaly/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python implementation of the **Bayesian Histogram-based Anomaly Detection (BHAD)** algorithm for unsupervised anomaly detection with explainability features.

## Overview

BHAD is an explainable anomaly detection method that leverages Bayesian inference and histogram-based modeling to identify outliers in high-dimensional datasets. The algorithm provides both global and local explainability due to its linear structure, making it particularly valuable for applications requiring interpretable results. For the algorithm, usage examples, and the API reference, see the [documentation](https://avoss84.github.io/bayes-anomaly/).

### Key Features

- **Explainable AI**: Provides both global and local explanations for anomaly predictions
- **Bayesian Approach**: Uses Bayesian inference for robust uncertainty quantification
- **High-Dimensional Data**: Handles high-dimensional datasets effectively
- **Unsupervised Learning**: No labeled data required for training
- **Linear Structure**: Interpretable model architecture

## Installation

### Using uv

```bash
uv venv --python 3.12
uv add bhad
```

### Using pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install bhad
```

The plotting helpers for the simulated toy data and the example notebooks need matplotlib: install `bhad[plot]` instead.

## Quick Start

```python
import numpy as np
import pandas as pd
from bhad.model import BHAD

# Load your data
X = pd.DataFrame(np.random.randn(1000, 10), 
                 columns=[f'feature_{i}' for i in range(10)])

# Create BHAD model with integrated discretization
model = BHAD(contamination=0.01, nbins=None, verbose=False)

# Fit the model and predict anomalies
anomaly_labels = model.fit_predict(X)        # Returns -1 for outliers, 1 for inliers
anomaly_scores = model.decision_function(X)
```

## Examples

The package includes Jupyter notebooks with practical examples:
- `Toy_Example.ipynb`: Simulated data demonstration
- `Titanic_Example.ipynb`: Real-world dataset application

## Research & Publications

This implementation is based on the following research papers:

1. **Vosseler, A. (2022)**: [Unsupervised Insurance Fraud Prediction Based on Anomaly Detector Ensembles](https://www.researchgate.net/publication/361463552_Unsupervised_Insurance_Fraud_Prediction_Based_on_Anomaly_Detector_Ensembles)

2. **Vosseler, A. (2023)**: [BHAD: Explainable anomaly detection using Bayesian histograms](https://www.researchgate.net/publication/364265660_BHAD_Explainable_anomaly_detection_using_Bayesian_histograms)

## Conference Presentations

- **PyCon DE & PyData Berlin 2023**: [Watch the presentation](https://www.youtube.com/watch?v=_8zfgPTD-d8&list=PLGVZCDnMOq0peDguAzds7kVmBr8avp46K&index=8)
- **MaxEnt 2023**: [42nd International Workshop on Bayesian Inference and Maximum Entropy Methods in Science and Engineering](https://www.mdpi.com/2673-9984/9/1/1), Max-Planck-Institute for Plasma Physics, Garching, Germany

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

Pull requests are squash-merged, and their title becomes the commit message, so it must follow [Conventional Commits](https://www.conventionalcommits.org/): `fix: ...` for bug fixes, `feat: ...` for new features, `feat!: ...` for breaking changes, and `docs:`, `chore:`, `ci:`, `test:` or `refactor:` for changes that do not go into the changelog. [release-please](https://github.com/googleapis/release-please) uses these titles to keep a release PR up to date; merging it bumps the version, updates `CHANGELOG.md`, tags the release and publishes it to PyPI.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use BHAD in your research, please cite:

```bibtex
@article{vosseler2022unsupervised,
  title={Unsupervised Insurance Fraud Prediction Based on Anomaly Detector Ensembles},
  author={Vosseler, Alexander},
  journal={Risks},
  volume={10},
  number={7},
  year={2022},
  month={June}
}
```
