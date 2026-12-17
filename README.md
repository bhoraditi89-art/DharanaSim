# DharanaSim - Jayakwadi Dam Breach & Flood Simulator

Interactive, physically-based 2D dam-breach flood simulation dashboard built for the **Jayakwadi Dam / Paithan corridor** along the Godavari River, Maharashtra.

## Features
- **Froehlich (2008) Breach Hydrograph:** Parameterized embankment breach outflow curve with live slider controls and CSV export.
- **2D Diffusive Shallow-Water Routing:** Routes floodwater over real **30 m SRTM GL1** satellite topography (output_SRTMGL1.tif, downsampled to dx ~ 120 m) with a directional dam-wall mask to prevent non-physical reservoir backflow.
- **Hazard Zone Classification:** Splits inundated area into Low (0.5-1.5 m), Moderate (1.5-3.0 m), and High (> 3.0 m) depth bands.
- **Scenario Comparison:** Compares validated Baseline (19,589 m3/s) vs. Extreme Overtopping (34,500 m3/s) runs.
- **Exports:** Download high-resolution flood extent PNG maps, summary metrics CSVs, and outflow hydrograph CSVs.

## Run Locally
pip install -r requirements.txt
streamlit run app.py
