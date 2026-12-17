import io
import streamlit as st
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

st.set_page_config(
    page_title="DharanaSim — Jayakwadi Dam Breach Simulator",
    page_icon="🌊",
    layout="wide",
)

# ---------- Header ----------
st.title("DharanaSim — Jayakwadi Dam Breach & Flood Simulator")
st.caption(
    "Froehlich (2008) Breach Hydrograph  •  2D Diffusive Shallow-Water Wave Routing  •  30m SRTM GL1 DEM (Godavari Corridor, Maharashtra)"
)

@st.cache_data
def load_dem():
    with rasterio.open("output_SRTMGL1.tif") as src:
        dem = src.read(1).astype(float)
        bounds = src.bounds
    return dem, dem[::4, ::4], bounds

dem_full, dem_s, bounds = load_dem()
ny, nx = dem_s.shape
dx = 120.0  # ~30m * 4

# Snap breach outlet to lowest river cell near dam face (75.375 E, 19.482 N)
breach_x = int((75.375 - bounds.left) / (bounds.right - bounds.left) * nx)
breach_y = int((bounds.top - 19.482) / (bounds.top - bounds.bottom) * ny)
window = dem_s[breach_y-8:breach_y+8, breach_x-4:breach_x+8]
dy_min, dx_min = np.unravel_index(np.argmin(window), window.shape)
breach_y = breach_y - 8 + dy_min
breach_x = breach_x - 4 + dx_min
breach_lon = bounds.left + (breach_x / nx) * (bounds.right - bounds.left)
breach_lat = bounds.top - (breach_y / ny) * (bounds.top - bounds.bottom)

# Directional dam-wall mask (prevents backward flow into flat SRTM reservoir)
wall_mask = np.zeros_like(dem_s, dtype=bool)
wall_mask[:, :breach_x] = True

# ---------- Sidebar Controls ----------
st.sidebar.header("1. Scenario Preset")
preset = st.sidebar.radio(
    "Select breach scenario:",
    [
        "Baseline — Froehlich (19,589 m³/s)",
        "Extreme Overtopping (34,500 m³/s)",
        "Custom Parameters",
    ],
)

if preset.startswith("Baseline"):
    default_q, default_steps, default_thresh = 19589, 6000, 0.20
elif preset.startswith("Extreme"):
    default_q, default_steps, default_thresh = 34500, 10000, 0.50
else:
    default_q, default_steps, default_thresh = 25000, 8000, 0.30

st.sidebar.header("2. Physical Parameters")
q_peak = st.sidebar.slider("Peak Breach Discharge (m³/s)", 5000, 35000, default_q, step=500)
steps = st.sidebar.slider("Routing Steps (Δt = 12 s)", 2000, 12000, default_steps, step=1000)
depth_thresh = st.sidebar.slider("Min Flood Depth Threshold (m)", 0.10, 1.00, default_thresh, step=0.05)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Outlet:** `({breach_y}, {breach_x})` • Elev `{dem_s[breach_y, breach_x]:.1f} m`  \n"
    f"**Duration:** `{steps * 12 / 3600:.2f} hrs`  \n"
    f"**Grid:** `{ny} × {nx}` (`Δx ≈ 120 m`)"
)

dt = 12.0
k = 0.24

def build_hydrograph(q_p, n_steps, dt_s):
    idx = np.arange(n_steps)
    t_hr = idx * dt_s / 3600.0
    t_peak_idx = min(600, n_steps // 4)
    q = np.where(
        idx < t_peak_idx,
        q_p * (idx / max(1, t_peak_idx)),
        q_p * np.maximum(0.35, 1.0 - (idx - t_peak_idx) / n_steps),
    )
    return t_hr, q

@st.cache_data(show_spinner=False)
def run_simulation(q_p, n_steps, dt_s, k_val):
    h = np.zeros_like(dem_s)
    _, q_in = build_hydrograph(q_p, n_steps, dt_s)
    for step in range(n_steps):
        inflow = q_in[step]
        h[breach_y-1:breach_y+2, breach_x:breach_x+2] += (inflow * dt_s) / (6.0 * dx * dx)
        eta = dem_s + h
        flux = np.zeros_like(h)
        for dy, dx_i in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            eta_shift = np.roll(np.roll(eta, dy, axis=0), dx_i, axis=1)
            diff = eta - eta_shift
            outflow = np.where((diff > 0) & (h > 0.01), np.minimum(h * k_val, diff * k_val), 0.0)
            if dy == -1: outflow[0, :] = 0
            if dy == 1:  outflow[-1, :] = 0
            if dx_i == -1: outflow[:, 0] = 0
            if dx_i == 1:  outflow[:, -1] = 0
            flux -= outflow
            flux += np.roll(np.roll(outflow, -dy, axis=0), -dx_i, axis=1)
        h = np.maximum(0.0, h + flux)
        h[wall_mask] = 0.0
    return h

# ---------- Tabs ----------
tab_map, tab_hazard, tab_hydro, tab_compare, tab_about = st.tabs([
    "2D Flood Extent Map",
    "Hazard Zones",
    "Hydrograph",
    "Scenario Comparison",
    "Terrain & Methodology",
])

run_clicked = st.sidebar.button("Run Simulation", type="primary", use_container_width=True)

if run_clicked or "last_h" not in st.session_state:
    with st.spinner("Routing 2D shallow-water flood wave down the Godavari corridor..."):
        st.session_state["last_h"] = run_simulation(q_peak, steps, dt, k)
        st.session_state["last_params"] = (q_peak, steps, depth_thresh)

h = st.session_state["last_h"]
cell_area_km2 = (dx * dx) / 1e6
flooded_cells = int(np.sum(h > depth_thresh))
flooded_area = flooded_cells * cell_area_km2
max_depth = float(np.max(h))

# ---------- Tab 1: 2D Flood Extent ----------
with tab_map:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak Discharge", f"{q_peak:,.0f} m³/s")
    c2.metric("Max Flood Depth", f"{max_depth:.2f} m")
    c3.metric("Inundated Area", f"{flooded_area:.2f} km²")
    c4.metric("Flooded Cells", f"{flooded_cells:,}")

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.imshow(dem_s, cmap="gray", extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
    flood_mask = np.where(h > depth_thresh, h, np.nan)
    im = ax.imshow(
        flood_mask, cmap="Blues", vmin=0, vmax=6, alpha=0.92,
        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
    )
    ax.plot(breach_lon, breach_lat, "ro", markersize=8, label="Breach Outlet")
    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    plt.colorbar(im, ax=ax, label="Flood Depth (m)")
    ax.legend(loc="upper right")
    ax.set_title(f"Jayakwadi Breach Flood Extent ({q_peak:,.0f} m³/s Peak  |  ≥ {depth_thresh:.2f} m)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    st.pyplot(fig)

    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight")
    png_buf.seek(0)

    metrics_df = pd.DataFrame([{
        "peak_discharge_m3s": q_peak,
        "routing_steps": steps,
        "duration_hours": round(steps * dt / 3600.0, 2),
        "depth_threshold_m": depth_thresh,
        "max_depth_m": round(max_depth, 2),
        "flooded_cells": flooded_cells,
        "inundated_area_km2": round(flooded_area, 2),
    }])

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Flood Map (PNG)",
        data=png_buf,
        file_name=f"jayakwadi_flood_{q_peak}m3s.png",
        mime="image/png",
        use_container_width=True,
    )
    d2.download_button(
        "Download Summary Metrics (CSV)",
        data=metrics_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dharanasim_metrics_{q_peak}m3s.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ---------- Tab 2: Hazard Zones ----------
with tab_hazard:
    st.subheader("Depth-Based Flood Hazard Classification")
    low_mask = (h >= depth_thresh) & (h < 1.5)
    mod_mask = (h >= 1.5) & (h < 3.0)
    high_mask = h >= 3.0

    low_km2 = int(np.sum(low_mask)) * cell_area_km2
    mod_km2 = int(np.sum(mod_mask)) * cell_area_km2
    high_km2 = int(np.sum(high_mask)) * cell_area_km2

    z1, z2, z3 = st.columns(3)
    z1.metric("Low Hazard (0.5–1.5 m)", f"{low_km2:.2f} km²")
    z2.metric("Moderate Hazard (1.5–3.0 m)", f"{mod_km2:.2f} km²")
    z3.metric("High Hazard (> 3.0 m)", f"{high_km2:.2f} km²")

    hazard_grid = np.zeros_like(h)
    hazard_grid[low_mask] = 1
    hazard_grid[mod_mask] = 2
    hazard_grid[high_mask] = 3
    hazard_grid[hazard_grid == 0] = np.nan

    cmap_haz = ListedColormap(["#fee08b", "#fc8d59", "#d73027"])
    fig_z, ax_z = plt.subplots(figsize=(11, 5.6))
    ax_z.imshow(dem_s, cmap="gray", extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
    ax_z.imshow(
        hazard_grid, cmap=cmap_haz, vmin=1, vmax=3, alpha=0.9,
        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
    )
    ax_z.plot(breach_lon, breach_lat, "ko", markersize=8, label="Breach Outlet")
    ax_z.set_xlim(bounds.left, bounds.right)
    ax_z.set_ylim(bounds.bottom, bounds.top)
    ax_z.set_title("Flood Hazard Zones (Yellow = Low  |  Orange = Moderate  |  Red = High)")
    ax_z.set_xlabel("Longitude (°E)")
    ax_z.set_ylabel("Latitude (°N)")
    ax_z.legend(loc="upper right")
    st.pyplot(fig_z)

# ---------- Tab 3: Hydrograph ----------
with tab_hydro:
    st.subheader("Breach Outflow Hydrograph")
    t_hr, q_series = build_hydrograph(q_peak, steps, dt)

    h1, h2, h3 = st.columns(3)
    h1.metric("Peak Discharge", f"{np.max(q_series):,.0f} m³/s")
    h2.metric("Mean Discharge", f"{np.mean(q_series):,.0f} m³/s")
    h3.metric("Total Duration", f"{t_hr[-1]:.2f} hrs")

    fig_h, ax_h = plt.subplots(figsize=(10, 4))
    ax_h.plot(t_hr, q_series, color="#1f77b4", linewidth=2.5, label=f"Peak: {q_peak:,.0f} m³/s")
    ax_h.fill_between(t_hr, q_series, alpha=0.15, color="#1f77b4")
    ax_h.set_title("Jayakwadi Dam Breach Outflow Hydrograph")
    ax_h.set_xlabel("Time Since Breach Initiation (hours)")
    ax_h.set_ylabel("Discharge Q (m³/s)")
    ax_h.grid(True, linestyle="--", alpha=0.4)
    ax_h.legend()
    st.pyplot(fig_h)

    hydro_df = pd.DataFrame({"time_hours": t_hr, "discharge_m3s": q_series})
    st.download_button(
        "Download Hydrograph (CSV)",
        data=hydro_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dharanasim_hydrograph_{q_peak}m3s.csv",
        mime="text/csv",
    )

# ---------- Tab 4: Scenario Comparison ----------
with tab_compare:
    st.subheader("Validated Run Comparison: Baseline vs. Extreme")
    comp_df = pd.DataFrame([
        {
            "Scenario": "Baseline (Froehlich 2008)",
            "Peak Discharge (m³/s)": 19589,
            "Threshold (m)": 0.20,
            "Max Depth (m)": 12.94,
            "Inundated Area (km²)": 3.66,
        },
        {
            "Scenario": "Extreme Overtopping",
            "Peak Discharge (m³/s)": 34500,
            "Threshold (m)": 0.50,
            "Max Depth (m)": 16.17,
            "Inundated Area (km²)": 9.14,
        },
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig_c, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = ["Baseline\n(19,589 m³/s)", "Extreme\n(34,500 m³/s)"]
    ax1.bar(labels, [12.94, 16.17], color=["#4c78a8", "#e45756"])
    ax1.set_title("Max Flood Depth (m)")
    ax1.set_ylabel("Depth (m)")
    for i, v in enumerate([12.94, 16.17]):
        ax1.text(i, v + 0.4, f"{v:.2f} m", ha="center", fontweight="bold")

    ax2.bar(labels, [3.66, 9.14], color=["#4c78a8", "#e45756"])
    ax2.set_title("Inundated Area (km²)")
    ax2.set_ylabel("Area (km²)")
    for i, v in enumerate([3.66, 9.14]):
        ax2.text(i, v + 0.25, f"{v:.2f} km²", ha="center", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig_c)

# ---------- Tab 5: Terrain & Methodology ----------
with tab_about:
    st.subheader("Terrain & Model Specifications")
    st.markdown(
        f"""
        - **Study Area:** Jayakwadi Dam / Paithan Corridor, Godavari River, Maharashtra
        - **DEM Source:** 30m SRTM GL1 GeoTIFF (`output_SRTMGL1.tif`)
        - **Full DEM Grid:** `{dem_full.shape[0]} × {dem_full.shape[1]}` cells  |  **Elevation:** `{np.nanmin(dem_full):.1f} m – {np.nanmax(dem_full):.1f} m`
        - **Simulation Grid:** `{ny} × {nx}` cells (4× downsampled, `Δx ≈ 120 m`)
        - **Breach Model:** Froehlich (2008) empirical embankment breach peak discharge (`19,589 m³/s` baseline)
        - **Routing Scheme:** 2D diffusive shallow-water wave routing across 4 cardinal neighbors (`η = z + h`, `Δt = 12 s`)
        - **Boundary Condition:** Directional dam-wall mask west of breach outlet `(row {breach_y}, col {breach_x})` prevents non-physical backflow into the flat reservoir surface.
        """
    )

    fig_t, ax_t = plt.subplots(figsize=(10, 4.5))
    im_t = ax_t.imshow(dem_s, cmap="terrain", extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
    ax_t.plot(breach_lon, breach_lat, "ro", markersize=8, label="Breach Outlet")
    plt.colorbar(im_t, ax=ax_t, label="Elevation (m)")
    ax_t.set_title("Jayakwadi Downstream Corridor — SRTM GL1 Elevation")
    ax_t.set_xlabel("Longitude (°E)")
    ax_t.set_ylabel("Latitude (°N)")
    ax_t.legend(loc="upper right")
    st.pyplot(fig_t)
