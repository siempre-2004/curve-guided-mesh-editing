# Curve-guided mesh editing

Lift the middle row of a 17 × 17 grid. Should the surface fold along the row or rise in a broad, soft ridge?

The two views show the original and edited meshes. The solid red line follows the mesh. The dashed line marks the target. Each slider change runs a new optimization in PyTorch on this mesh.

## Run locally

From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Leave **Curve lift** at 0.30 and compare **Smoothness weight** at 0.1 and 20. Rotate the edited view until you see the ridge in profile. Check the mean curve error and the drift of the fixed vertices below the plots.

## Give the ridge a flat top

In [app.py](app.py), the target lift falls off toward the ends of the row. [Fork the demo](https://github.com/siempre-2004/curve-guided-mesh-editing/fork) and change this line in `edit_mesh`

```python
target[:, 2] += height * (1 - x.square())
```

to

```python
target[:, 2] += height * (1 - x.pow(4))
```

The endpoints and peak height stay the same. The shoulders of the target rise. How closely does the mesh follow them at the higher smoothness setting?

The grid and curve indices are fixed. Importing an arbitrary mesh or drawing a new curve would require a separate selection step.
