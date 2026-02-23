# Aurora Earth Foundation Model

An AI weather prediction system inspired by **Aurora** (Bodnar et al., *Nature*, 2025) - "A foundation model for the Earth system."

![PyTorch](https://img.shields.io/badge/PyTorch-Model-red)
![Flask](https://img.shields.io/badge/Flask-Web_App-green)
![Leaflet](https://img.shields.io/badge/Leaflet.js-Map-blue)

## Overview

This project implements a simplified version of Microsoft's Aurora model architecture for Earth system prediction, complete with an interactive web application for weather forecasting visualization.

### Key Features

- **Aurora-inspired Architecture** (PyTorch)
  - Perceiver-based encoder/decoder for heterogeneous weather data
  - 3D Swin Transformer U-Net backbone
  - Autoregressive rollout for multi-step prediction
  - ~1.28M trainable parameters (educational scale)

- **Interactive Web Application**
  - Global weather map visualization (Leaflet.js + CartoDB dark tiles)
  - Real-time forecast animation with timeline controls
  - Multiple weather variables (Temperature, Wind, Pressure)
  - Latitude profile charts and forecast evolution graphs
  - In-browser model training with loss visualization
  - Physics-based simulation as baseline comparison

- **Weather Variables**
  - Surface (4): 2m Temperature, 10m U/V Wind, Mean Sea Level Pressure
  - Atmospheric (5 x 6 levels): Geopotential, Temperature, U/V Wind, Specific Humidity
  - Pressure levels: 50, 100, 200, 500, 850, 1000 hPa

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5001** in your browser.

## Architecture

```
Aurora Earth Model (Simplified)
├── Perceiver Encoder
│   ├── Variable-specific patch embeddings
│   ├── Fourier position encoding
│   └── Cross-attention: physical levels → 3 latent levels
├── 3D Swin Transformer U-Net
│   ├── Window attention (3D)
│   ├── 4 transformer blocks
│   └── Skip connections (U-Net)
└── Perceiver Decoder
    ├── Cross-attention: latent levels → physical levels
    └── Variable-specific output heads
```

### How It Works

1. **Input**: Two consecutive weather states (t-1, t) with surface + atmospheric variables
2. **Encode**: Perceiver compresses heterogeneous inputs into 3D latent representation
3. **Process**: Swin Transformer evolves the latent state forward in time
4. **Decode**: Perceiver reconstructs weather variables from latent state
5. **Rollout**: Autoregressive prediction for arbitrary forecast horizons

## Project Structure

```
earth_foundation_model/
├── app.py                  # Flask web server
├── aurora_model.py         # PyTorch model architecture
├── templates/
│   └── index.html          # Frontend (Leaflet.js + Chart.js)
├── requirements.txt
└── README.md
```

## References

- Bodnar, C. et al. "A foundation model for the Earth system." *Nature* 641, 1180-1188 (2025).
- Microsoft Aurora: https://github.com/microsoft/aurora
- Liu, Z. et al. "Swin Transformer V2." CVPR 2022.
- Jaegle, A. et al. "Perceiver: General perception with iterative attention." ICML 2021.

## License

MIT License
