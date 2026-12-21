# Installation

## uv

```bash
uv venv --python 3.12
uv add bhad
```

## pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install bhad
```

## Plotting (optional)

`mvt2mixture.show2D` and `show3D`, which plot the simulated toy data, need matplotlib. Install it with the `plot` extra (`uv add 'bhad[plot]'` or `pip install 'bhad[plot]'`). The example notebooks use matplotlib as well.
