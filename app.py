import numpy as np
import plotly.graph_objects as go
import streamlit as st

from mesh import ENERGIES, N, PROFILES, edit_mesh


def surface(edit, *, after, heatmap):
    vertices = edit.vertices if after else edit.original
    paint = dict(color="#7BA9AA")
    if heatmap and after:
        paint = dict(
            intensity=edit.dz, cmin=-0.6, cmax=0.6, showscale=False,
            colorscale=[[0, "#2059A5"], [0.5, "#E4E4DB"], [1, "#DC7736"]],
        )
    x, y, z = vertices.T
    i, j, k = edit.faces.T
    fig = go.Figure(go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k, opacity=0.88, showlegend=False,
        customdata=edit.dz if after else np.zeros(len(x)),
        hovertemplate="x %{x:.3f} · y %{y:.3f}<br>z %{z:.4f} · Δz %{customdata:.5f}<extra></extra>",
        **paint,
    ))
    points = vertices[edit.curve]
    fig.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode="lines+markers", line=dict(color="#AA2246", width=7),
        marker=dict(size=3), name="Surface curve",
    ))
    if after:
        tx, ty, tz = edit.target.T
        fig.add_trace(go.Scatter3d(
            x=tx, y=ty, z=tz, mode="lines",
            line=dict(color="#39247F", width=5, dash="dash"), name="Target",
        ))
    xy = dict(range=[-1.08, 1.08], dtick=0.5)
    # Bending can overshoot the requested lift near a pinned edge.
    z_limit = max(0.8, 1.08 * np.abs(edit.vertices[:, 2]).max())
    fig.update_layout(
        height=420, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", x=0, y=1.02),
        scene=dict(
            xaxis=xy, yaxis=xy, zaxis=dict(range=[-z_limit, z_limit], dtick=0.4),
            aspectmode="data", camera=dict(eye=dict(x=1.25, y=-1.55, z=1.0)),
            uirevision="keep-camera",
        ),
    )
    return fig


def section(edit):
    # A cut through the strongest part of the guide still shows nonzero
    # displacement for the wave, whose center is a node.
    requested = edit.target[:, 2] - edit.original[edit.curve, 2]
    column = int(np.argmax(np.abs(requested))) if requested.any() else N // 2
    ids = np.arange(column, N * N, N)
    guide = edit.curve[column]
    fig = go.Figure(go.Scatter(
        x=edit.original[ids, 1], y=edit.dz[ids],
        mode="lines+markers", line=dict(color="#16877F"), name="Solved",
    ))
    fig.add_trace(go.Scatter(
        x=[edit.original[guide, 1]], y=[requested[column]], mode="markers",
        marker=dict(color="#AA2246", size=13, symbol="circle-open", line_width=2),
        name="Target",
    ))
    fig.update_layout(
        xaxis_title=f"y at x = {edit.original[guide, 0]:.3f}", yaxis_title="Δz",
        yaxis_rangemode="tozero", legend=dict(orientation="h", y=1.18),
        height=260, margin=dict(l=5, r=15, t=20, b=5),
    )
    return fig


def reset():
    for key in ("profile", "row", "lift", "energy", "smoothness", "pinned", "heatmap"):
        st.session_state.pop(key, None)


st.set_page_config(page_title="Curve-guided mesh editing", layout="wide")
with st.sidebar:
    st.subheader("Target curve")
    profile = st.selectbox("Profile", PROFILES, key="profile")
    row = st.slider("Grid row", 1, N - 2, N // 2, key="row")
    lift = st.slider("Curve lift", -0.60, 0.60, 0.30, 0.05, key="lift")
    st.subheader("Surface")
    energy = st.selectbox("Smoothing", ENERGIES, key="energy")
    smoothness = st.slider("Smoothness weight", 0.1, 20.0, 3.0, 0.1, key="smoothness")
    pinned = st.toggle("Pin the entire boundary", key="pinned")
    heatmap = st.toggle("Color by displacement", value=True, key="heatmap")
    st.button("Reset controls", on_click=reset)

edit = edit_mesh(
    lift=lift, row=row, profile=profile, smoothness=smoothness,
    energy=energy, pinned=pinned,
)
st.title("Curve-guided mesh editing")
st.write("Move one row of a 17 × 17 grid. Switch the smoothing model to see how far the edit travels.")
if energy == "Edge tension":
    st.caption("Edge tension penalizes differences in displacement between neighboring vertices.")
else:
    st.caption("Laplacian bending penalizes deviations from nearby displacements, weighted by vertex degree.")

before, after = st.columns(2)
with before:
    st.subheader("Original")
    st.plotly_chart(surface(edit, after=False, heatmap=False), key="before")
with after:
    st.subheader("Edited")
    st.plotly_chart(surface(edit, after=True, heatmap=heatmap), key="after")
if heatmap:
    st.caption("Blue drops below the original surface. Orange rises above it. Colors saturate at ±0.60.")
st.caption("Drag to rotate. The dashed target can overlap the solid curve when the fit is close.")
for col, (name, value) in zip(st.columns(4), edit.metrics.items()):
    col.metric(name, f"{value} / {N * N}" if isinstance(value, int) else f"{value:.5f}")

st.download_button(
    "Download edited mesh (.obj)", data=edit.obj(),
    file_name=f"{profile.lower()}-row-{row}.obj", mime="model/obj",
)
with st.expander("Inspect a cross-section"):
    st.write("The cut runs across the rows at the largest requested lift or drop.")
    st.plotly_chart(section(edit), key="section")
    st.caption("Boundary drift excludes the two ends of the guide. The OBJ contains all 289 vertices and 512 triangles, with Z up.")
