# Curve-guided mesh editing

I asked the second row in from the edge to rise by 0.30. With one smoothing model, the highest displacement showed up two rows farther in.

[![The same orange guide lifts two surfaces. The displacement peak stays on the guide with edge tension and moves past it with Laplacian bending.](comparison.svg)](https://siempre-2004.github.io/projects/mesh-editing.html)

The plots follow the center column of each 17 × 17 grid. The dashed line marks the guide. Follow the green dot to see where the surface moves the most.

[Try it in your browser](https://siempre-2004.github.io/projects/mesh-editing.html) · [Fork the Python editor](https://github.com/siempre-2004/curve-guided-mesh-editing/fork)

In the browser, choose **Try an overshoot** and switch between **Laplacian bending** and **Edge tension**. Pull an orange point to draw your own curve. The Python app below puts the original and edited meshes side by side and lets you inspect a cross-section. Both export OBJ files.

## Run locally

Use Python 3.11 or 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. On Windows you can skip activation by replacing `python` in both commands with `.\.venv\Scripts\python.exe`.

## Where the peak moves

Start with **Parabola** and **Curve lift** at 0.30. Set **Grid row** to 2, **Smoothness weight** to 20 and turn on **Pin the entire boundary**.

| Smoothing | Mean curve error | Peak displacement | Vertices moving at least 0.01 |
| --- | ---: | ---: | ---: |
| Edge tension | 0.00214 | 0.29670 | 196 |
| Laplacian bending | 0.00320 | 0.41548 | 205 |

Open **Inspect a cross-section**. Edge tension makes a ridge along the guide. Bending penalizes abrupt changes in slope, so the surface keeps rising past the guide before it turns back toward the opposite edge.

Try **Quartic** for broader shoulders or **Wave** for a lift on one side and a dip on the other. The heatmap shows the change in height. Orange rises, blue falls. Turn pinning off to see how much the boundary drifts.

## Change the experiment

[Fork the project](https://github.com/siempre-2004/curve-guided-mesh-editing/fork) and look at `profile_values` in [mesh.py](mesh.py). For a narrower peak, replace the parabola's `return 1 - x**2` with `return (1 - x**2)**3`. Both ends stay at zero and the center still reaches one. Compare the number of vertices that move at least 0.01.

The solver also works without Streamlit. With NumPy installed, run this from the repository root.

```python
from pathlib import Path
from mesh import edit_mesh

edit = edit_mesh(row=2, smoothness=20, energy="Laplacian bending", pinned=True)
print(edit.metrics)
Path("ridge.obj").write_text(edit.obj(), encoding="ascii")
```

## How it works

Only the vertical offsets change. The original surface stays intact beneath them. The solver minimizes the sum of three terms.

- **Guide** — 40 times the mean squared difference between the requested and actual offsets on the selected row.
- **Boundary** — 40 times the mean squared offset on the perimeter, excluding the two guide endpoints. Pinning replaces this penalty with exact zero offsets on the entire perimeter.
- **Smoothing** — the selected weight times either the mean squared offset difference across 544 horizontal and vertical edges or the mean squared graph Laplacian across 289 vertices. The Laplacian at a vertex is its degree times its offset minus the sum of its neighbors’ offsets.

NumPy solves the resulting linear system directly. The default parabola on row 8 with edge tension, weight 3 and a soft boundary uses the same objective as the [original PyTorch experiment](legacy/app.py). Its 180 Adam steps approximate the optimum. To run it separately, install `legacy/requirements.txt` in a fresh environment and run `python -m streamlit run legacy/app.py`.

The OBJ stores 289 vertices and 512 triangles with Z up. Input is limited to this grid and one horizontal guide. The dense solve is intended for small meshes.

## Tests

Run `python -m unittest -v test_mesh test_app` after installing the main requirements. For the numerical checks and OBJ round trip alone, NumPy and `python -m unittest -v test_mesh` are enough.
