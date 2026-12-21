# Installation

bhad needs Python 3.12 or newer. It works with numpy 1.26 to 2.x, pandas 2.1.1 to 3.x, scipy 1.11.2 to 1.x and scikit-learn 1.3.1 to 1.x; the tests run on the lowest and the newest of these versions.

## uv

```bash
uv venv --python 3.12
uv pip install bhad
```

## pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install bhad
```

## Plotting (optional)

`mvt2mixture.show2D` and `show3D`, which plot the simulated toy data, need matplotlib. Install it with the `plot` extra (`uv pip install 'bhad[plot]'` or `pip install 'bhad[plot]'`). The example notebooks use matplotlib as well.
