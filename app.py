"""
Earth Foundation Model - Web Application
Flask backend + Leaflet.js / Plotly frontend for weather prediction
"""

import os
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from aurora_model import (
    AuroraEarthModel, WeatherDataset, create_demo_model,
    train_model, SURFACE_VARS, ATMOS_VARS, PRESSURE_LEVELS,
)

app = Flask(__name__)

# Global state
MODEL = None
MODEL_TRAINED = False
TRAIN_HISTORY = []
CURRENT_STATE = None  # latest weather state for rollout


def get_or_create_model():
    """Load or create the Aurora model."""
    global MODEL, MODEL_TRAINED
    if MODEL is None:
        MODEL = create_demo_model(d_model=128, n_blocks=4)
        # Try to load saved weights
        weight_path = os.path.join(os.path.dirname(__file__), 'aurora_demo.pth')
        if os.path.exists(weight_path):
            MODEL.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True))
            MODEL_TRAINED = True
            print("[INFO] Loaded pre-trained weights")
    return MODEL


def generate_realistic_weather(H=32, W=64, base_temp=15.0):
    """
    Generate realistic-looking weather data for visualization.
    Uses physical approximations for temperature, wind, pressure patterns.
    """
    lat = np.linspace(90, -90, H)
    lon = np.linspace(-180, 180, W, endpoint=False)
    LON, LAT = np.meshgrid(lon, lat)

    # 2m Temperature: latitude-dependent + random perturbations
    temp_base = base_temp - 40 * np.abs(LAT) / 90  # colder at poles
    temp_base += 5 * np.sin(np.radians(LON) * 2)   # longitudinal variation
    temp_noise = _smooth_noise(H, W) * 8
    temperature = temp_base + temp_noise

    # Wind fields (geostrophic approximation)
    u_wind = _smooth_noise(H, W) * 15 + 5 * np.cos(np.radians(LAT) * 3)
    v_wind = _smooth_noise(H, W) * 10

    # Mean Sea Level Pressure
    pressure = 1013.25 + _smooth_noise(H, W) * 20
    # Add low pressure systems
    n_lows = np.random.randint(2, 5)
    for _ in range(n_lows):
        cy, cx = np.random.randint(5, H-5), np.random.randint(5, W-5)
        r = np.sqrt((np.arange(H)[:, None] - cy)**2 + (np.arange(W)[None, :] - cx)**2)
        pressure -= 15 * np.exp(-r**2 / 50)

    surface = np.stack([temperature, u_wind, v_wind, pressure], axis=0)

    # Atmospheric variables at pressure levels
    atmosphere = np.zeros((5, 6, H, W))
    for lev_idx, lev in enumerate(PRESSURE_LEVELS):
        scale = lev / 1000.0
        atmosphere[0, lev_idx] = 9.81 * (44330 * (1 - (lev/1013.25)**0.1903)) + _smooth_noise(H, W) * 100  # Geopotential
        atmosphere[1, lev_idx] = temperature - 6.5 * (1 - scale) * 10 + _smooth_noise(H, W) * 3  # Temperature
        atmosphere[2, lev_idx] = u_wind * (0.5 + 0.5 * (1 - scale)) + _smooth_noise(H, W) * 5  # U-Wind
        atmosphere[3, lev_idx] = v_wind * (0.5 + 0.5 * (1 - scale)) + _smooth_noise(H, W) * 3  # V-Wind
        atmosphere[4, lev_idx] = np.maximum(0, 0.01 * scale + _smooth_noise(H, W) * 0.005)  # Humidity

    return surface, atmosphere


def _smooth_noise(H, W, passes=5):
    """Generate spatially correlated noise."""
    noise = np.random.randn(H, W)
    kernel = np.ones((5, 5)) / 25
    from scipy.ndimage import convolve
    for _ in range(passes):
        noise = convolve(noise, kernel, mode='wrap')
    return noise


def evolve_weather(surface, atmosphere, dt_hours=6):
    """
    Simple physics-based weather evolution for demo.
    Applies advection + diffusion + coriolis effects.
    """
    H, W = surface.shape[1], surface.shape[2]
    new_surface = surface.copy()
    new_atmosphere = atmosphere.copy()

    # Advect temperature by wind
    u = surface[1] * dt_hours * 3600 / (111000 * W / 360)  # rough pixel displacement
    v = surface[2] * dt_hours * 3600 / (111000 * H / 180)

    # Simple diffusion + small random evolution
    diff_kernel = np.array([[0.05, 0.1, 0.05],
                            [0.1,  0.4, 0.1],
                            [0.05, 0.1, 0.05]])
    from scipy.ndimage import convolve

    for i in range(4):
        new_surface[i] = convolve(surface[i], diff_kernel, mode='wrap')
        new_surface[i] += np.random.randn(H, W) * 0.3

    # Pressure systems move and evolve
    new_surface[3] += _smooth_noise(H, W) * 0.5

    # Atmospheric evolution
    for lev in range(6):
        for v_idx in range(5):
            new_atmosphere[v_idx, lev] = convolve(atmosphere[v_idx, lev], diff_kernel, mode='wrap')
            new_atmosphere[v_idx, lev] += np.random.randn(H, W) * 0.2

    return new_surface, new_atmosphere


def weather_to_json(surface, atmosphere, step=0, total_steps=1):
    """Convert weather arrays to JSON-serializable format for frontend."""
    H, W = surface.shape[1], surface.shape[2]
    lat = np.linspace(90, -90, H).tolist()
    lon = np.linspace(-180, 180, W, endpoint=False).tolist()

    # Downsample for JSON size
    ds = max(1, H // 32)
    lat_ds = lat[::ds]
    lon_ds = lon[::ds]

    result = {
        'step': step,
        'total_steps': total_steps,
        'lead_time_hours': step * 6,
        'lat': lat_ds,
        'lon': lon_ds,
        'surface': {},
        'atmosphere': {},
    }

    for i, name in enumerate(SURFACE_VARS):
        field = surface[i, ::ds, ::ds]
        result['surface'][name] = {
            'data': np.round(field, 2).tolist(),
            'min': float(np.nanmin(field)),
            'max': float(np.nanmax(field)),
            'mean': float(np.nanmean(field)),
            'unit': ['K', 'm/s', 'm/s', 'hPa'][i],
        }

    for i, name in enumerate(ATMOS_VARS):
        result['atmosphere'][name] = {}
        for lev_idx, lev in enumerate(PRESSURE_LEVELS):
            field = atmosphere[i, lev_idx, ::ds, ::ds]
            result['atmosphere'][name][f'{lev}hPa'] = {
                'data': np.round(field, 2).tolist(),
                'min': float(np.nanmin(field)),
                'max': float(np.nanmax(field)),
            }

    return result


# ============================================================
# Routes
# ============================================================

@app.route('/')
def index():
    model = get_or_create_model()
    return render_template('index.html',
                           model_params=f"{model.count_parameters():,}",
                           model_trained=MODEL_TRAINED)


@app.route('/api/model_info')
def model_info():
    model = get_or_create_model()
    return jsonify({
        'parameters': model.count_parameters(),
        'trained': MODEL_TRAINED,
        'architecture': {
            'encoder': 'Perceiver (cross-attention)',
            'backbone': '3D Swin Transformer U-Net',
            'decoder': 'Perceiver (cross-attention)',
            'surface_vars': SURFACE_VARS,
            'atmos_vars': ATMOS_VARS,
            'pressure_levels': PRESSURE_LEVELS,
            'd_model': 128,
            'n_blocks': 4,
            'latent_levels': 3,
            'patch_size': 4,
        },
        'train_history': TRAIN_HISTORY,
    })


@app.route('/api/train', methods=['POST'])
def train():
    global MODEL, MODEL_TRAINED, TRAIN_HISTORY
    data = request.get_json() or {}
    epochs = min(data.get('epochs', 10), 30)

    model = get_or_create_model()
    dataset = WeatherDataset(n_samples=100, H=32, W=64)

    history = train_model(model, dataset, epochs=epochs, lr=1e-4)
    TRAIN_HISTORY = history
    MODEL_TRAINED = True

    # Save weights
    weight_path = os.path.join(os.path.dirname(__file__), 'aurora_demo.pth')
    torch.save(model.state_dict(), weight_path)

    return jsonify({
        'success': True,
        'epochs': epochs,
        'final_loss': history[-1],
        'history': history,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Run weather prediction (model or physics-based)."""
    global CURRENT_STATE
    data = request.get_json() or {}
    n_steps = min(data.get('steps', 4), 20)
    use_model = data.get('use_model', False) and MODEL_TRAINED
    base_temp = data.get('base_temp', 15.0)

    # Generate initial state
    surface0, atmos0 = generate_realistic_weather(H=32, W=64, base_temp=base_temp)
    surface1, atmos1 = evolve_weather(surface0, atmos0, dt_hours=6)

    predictions = []
    predictions.append(weather_to_json(surface0, atmos0, step=0, total_steps=n_steps + 1))
    predictions.append(weather_to_json(surface1, atmos1, step=1, total_steps=n_steps + 1))

    if use_model and MODEL is not None:
        # Use Aurora model for prediction
        MODEL.eval()
        s0 = torch.tensor(surface0, dtype=torch.float32).unsqueeze(0)
        a0 = torch.tensor(atmos0, dtype=torch.float32).unsqueeze(0)
        s1 = torch.tensor(surface1, dtype=torch.float32).unsqueeze(0)
        a1 = torch.tensor(atmos1, dtype=torch.float32).unsqueeze(0)

        rollout = MODEL.rollout(s0, a0, s1, a1, n_steps=n_steps)
        for i, (s_pred, a_pred) in enumerate(rollout):
            s_np = s_pred.squeeze(0).numpy()
            a_np = a_pred.squeeze(0).numpy()
            predictions.append(weather_to_json(s_np, a_np, step=i + 2, total_steps=n_steps + 2))
    else:
        # Physics-based evolution
        s_cur, a_cur = surface1, atmos1
        for i in range(n_steps):
            s_next, a_next = evolve_weather(s_cur, a_cur, dt_hours=6)
            predictions.append(weather_to_json(s_next, a_next, step=i + 2, total_steps=n_steps + 2))
            s_cur, a_cur = s_next, a_next

    return jsonify({
        'predictions': predictions,
        'method': 'Aurora AI Model' if use_model else 'Physics-based Simulation',
        'n_steps': len(predictions),
    })


if __name__ == '__main__':
    get_or_create_model()
    print("=" * 60)
    print("  Earth Foundation Model - Web Server")
    print("  Open http://localhost:5001 in your browser")
    print("=" * 60)
    app.run(debug=False, host='0.0.0.0', port=5001)
