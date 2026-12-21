# Bayesian Histogram Anomaly Detection

BHAD is a Python package for unsupervised anomaly detection. Each feature is modelled as a histogram. The score of an observation is a sum of how unusual that observation's bins are, so the same sum explains the score feature by feature.

## Start here

- [Algorithm](algorithm.md) — the model, the score, and the explanations
- [Installation](installation.md)
- [Quick start](quickstart.md)
- [Examples](examples/toy.md) on simulated data and the [Titanic data](examples/titanic.md)
- [API reference](api/model.md)

## Papers and talks

The derivation is in [Vosseler (2022), Unsupervised Insurance Fraud Prediction Based on Anomaly Detector Ensembles](https://www.mdpi.com/2227-9091/10/7/132), *Risks* 10(7). The explainability of the linear score is the subject of [Vosseler (2023), BHAD: Explainable anomaly detection using Bayesian histograms](https://www.researchgate.net/publication/364265660_BHAD_Explainable_anomaly_detection_using_Bayesian_histograms).

The work was presented at [PyCon DE & PyData Berlin 2023](https://www.youtube.com/watch?v=_8zfgPTD-d8&list=PLGVZCDnMOq0peDguAzds7kVmBr8avp46K&index=8) and at [MaxEnt 2023](https://www.mdpi.com/2673-9984/9/1/1), the 42nd International Workshop on Bayesian Inference and Maximum Entropy Methods in Science and Engineering, at the Max Planck Institute for Plasma Physics in Garching.
