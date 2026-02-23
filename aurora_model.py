"""
Aurora-inspired Earth Foundation Model (Simplified)
=====================================================
Based on: "A foundation model for the Earth system"
(Bodnar et al., Nature, 2025)

Architecture:
  1. Perceiver Encoder  - heterogeneous inputs -> 3D latent representation
  2. Swin Transformer   - evolves latent state forward in time
  3. Perceiver Decoder  - latent representation -> physical predictions

This is an educational/demo implementation that captures the key
architectural ideas from Aurora while being trainable on a single machine.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ============================================================
# 1. Perceiver Encoder (Section B.1 of paper)
# ============================================================

class FourierEncoding(nn.Module):
    """Fourier position encoding used in Aurora for spatial/temporal info."""
    def __init__(self, d_model: int, max_freq: float = 100.0):
        super().__init__()
        self.d_model = d_model
        freqs = torch.exp(
            torch.linspace(0, math.log(max_freq), d_model // 2)
        )
        self.register_buffer('freqs', freqs)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """positions: (..., ) -> (..., d_model)"""
        x = positions.unsqueeze(-1) * self.freqs
        return torch.cat([x.sin(), x.cos()], dim=-1)


class PerceiverCrossAttention(nn.Module):
    """
    Cross-attention module for Perceiver encoder/decoder.
    Maps between physical levels and latent levels.
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, keys_values: torch.Tensor) -> torch.Tensor:
        """
        queries: (B, N_q, D)
        keys_values: (B, N_kv, D)
        returns: (B, N_q, D)
        """
        B, Nq, D = queries.shape
        Nkv = keys_values.shape[1]

        q = self.q_proj(self.norm_q(queries))
        k = self.k_proj(self.norm_kv(keys_values))
        v = self.v_proj(self.norm_kv(keys_values))

        # Multi-head reshape
        q = q.view(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Nkv, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Nkv, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, Nq, D)
        return self.out_proj(out)


class AuroraEncoder(nn.Module):
    """
    Perceiver-based encoder that maps heterogeneous weather variables
    to a standardized 3D latent representation.

    Paper: "treats all variables as H x W images, splits into P x P patches,
    maps to embedding vectors using variable-specific linear transformations"
    """
    def __init__(
        self,
        surface_vars: int = 4,      # e.g., T2m, U10, V10, MSL
        atmos_vars: int = 5,         # e.g., Z, T, U, V, Q
        pressure_levels: int = 6,    # e.g., 50,100,200,500,850,1000 hPa
        latent_levels: int = 3,      # Aurora uses L=3 latent levels
        patch_size: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.latent_levels = latent_levels

        # Variable-specific patch embeddings (paper Sec B.1)
        patch_dim = patch_size * patch_size
        self.surface_embed = nn.Linear(patch_dim * surface_vars, d_model)
        self.atmos_embed = nn.Linear(patch_dim * atmos_vars, d_model)

        # Pressure level encoding
        self.level_encoding = nn.Embedding(pressure_levels + 1, d_model)  # +1 for surface
        # Surface gets a separate learned vector
        self.surface_encoding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Fourier encodings for position, time, patch area
        self.pos_encoding = FourierEncoding(d_model)

        # Perceiver cross-attention: physical levels -> latent levels
        self.latent_queries = nn.Parameter(torch.randn(1, latent_levels, d_model) * 0.02)
        self.cross_attn = PerceiverCrossAttention(d_model, n_heads)

        # Feed-forward after cross-attention
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert (B, C, H, W) -> (B, num_patches, C * P * P)
        """
        B, C, H, W = x.shape
        P = self.patch_size
        nH, nW = H // P, W // P
        x = x.reshape(B, C, nH, P, nW, P)
        x = x.permute(0, 2, 4, 1, 3, 5)  # (B, nH, nW, C, P, P)
        x = x.reshape(B, nH * nW, C * P * P)
        return x

    def forward(
        self,
        surface: torch.Tensor,       # (B, S_vars, H, W)
        atmosphere: torch.Tensor,     # (B, A_vars, C_levels, H, W)
    ) -> torch.Tensor:
        """
        Returns: (B, latent_levels, nH*nW, d_model) - 3D latent representation
        """
        B, Sv, H, W = surface.shape
        _, Av, C, _, _ = atmosphere.shape

        # Patchify surface: (B, num_patches, Sv*P*P)
        surf_patches = self.patchify(surface)  # (B, nP, Sv*P*P)
        surf_emb = self.surface_embed(surf_patches) + self.surface_encoding  # (B, nP, D)

        # Patchify atmosphere per level
        atmos_emb_list = []
        for lev in range(C):
            atmos_level = atmosphere[:, :, lev, :, :]  # (B, Av, H, W)
            atmos_patches = self.patchify(atmos_level)  # (B, nP, Av*P*P)
            emb = self.atmos_embed(atmos_patches) + self.level_encoding(
                torch.tensor(lev, device=surface.device)
            )
            atmos_emb_list.append(emb)

        # Stack all levels: surface + atmospheric
        # (B, (C+1)*nP, D)
        all_levels = torch.cat([surf_emb.unsqueeze(1)] +
                               [e.unsqueeze(1) for e in atmos_emb_list], dim=1)
        # all_levels: (B, C+1, nP, D) -> reshape to (B*nP, C+1, D) for Perceiver
        nP = surf_emb.shape[1]
        all_levels = all_levels.permute(0, 2, 1, 3).reshape(B * nP, C + 1, self.d_model)

        # Perceiver: compress physical levels to latent levels
        latent_q = self.latent_queries.expand(B * nP, -1, -1)
        latent = self.cross_attn(latent_q, all_levels)  # (B*nP, L, D)
        latent = latent + self.ffn(latent)

        # Reshape to 3D: (B, L, nP, D)
        latent = latent.reshape(B, nP, self.latent_levels, self.d_model)
        latent = latent.permute(0, 2, 1, 3)  # (B, L, nP, D)

        return latent


# ============================================================
# 2. Swin Transformer Backbone (Simplified 3D Swin)
# ============================================================

class WindowAttention3D(nn.Module):
    """Simplified 3D window attention from Swin Transformer."""
    def __init__(self, d_model: int, n_heads: int = 4, window_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, N, D) where L=latent levels, N=spatial patches"""
        B, L, N, D = x.shape
        W = self.window_size

        # Pad N to be divisible by window_size
        pad = (W - N % W) % W
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        _, _, N_pad, _ = x.shape
        n_windows = N_pad // W

        # Reshape into windows: (B*L*n_windows, W, D)
        x = x.reshape(B * L, n_windows, W, D)
        x = x.reshape(B * L * n_windows, W, D)

        # QKV
        qkv = self.qkv(x).reshape(-1, W, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, W, D)
        out = self.proj(out)

        # Reshape back
        out = out.reshape(B * L, n_windows, W, D)
        out = out.reshape(B, L, N_pad, D)
        if pad > 0:
            out = out[:, :, :N, :]

        return out


class SwinTransformerBlock3D(nn.Module):
    """Single Swin Transformer block with 3D window attention."""
    def __init__(self, d_model: int, n_heads: int = 4, window_size: int = 4,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = WindowAttention3D(d_model, n_heads, window_size)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * mlp_ratio), d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SwinBackbone(nn.Module):
    """
    Simplified 3D Swin Transformer U-Net backbone.
    Paper uses 48 blocks; we use a configurable smaller number.
    """
    def __init__(self, d_model: int = 256, n_blocks: int = 6,
                 n_heads: int = 4, window_size: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(d_model, n_heads, window_size)
            for _ in range(n_blocks)
        ])
        # Skip connection projection (U-Net style)
        self.skip_proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, N, D)"""
        # Encoder path with skip connections
        skips = []
        mid = len(self.blocks) // 2

        for i, block in enumerate(self.blocks):
            if i < mid:
                skips.append(x)
            x = block(x)
            if i >= mid and len(skips) > 0:
                skip = skips.pop()
                x = self.skip_proj(torch.cat([x, skip], dim=-1))

        return x


# ============================================================
# 3. Perceiver Decoder
# ============================================================

class AuroraDecoder(nn.Module):
    """
    Perceiver-based decoder that maps latent 3D representation
    back to physical weather variables.
    """
    def __init__(
        self,
        surface_vars: int = 4,
        atmos_vars: int = 5,
        pressure_levels: int = 6,
        latent_levels: int = 3,
        patch_size: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
    ):
        super().__init__()
        self.surface_vars = surface_vars
        self.atmos_vars = atmos_vars
        self.pressure_levels = pressure_levels
        self.patch_size = patch_size
        self.d_model = d_model

        # Level queries for decoding
        self.level_queries = nn.Parameter(
            torch.randn(1, pressure_levels + 1, d_model) * 0.02
        )

        # Cross-attention: latent levels -> physical levels
        self.cross_attn = PerceiverCrossAttention(d_model, n_heads)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

        # Unpatchify projections
        patch_dim = patch_size * patch_size
        self.surface_head = nn.Linear(d_model, patch_dim * surface_vars)
        self.atmos_head = nn.Linear(d_model, patch_dim * atmos_vars)

    def unpatchify(self, x: torch.Tensor, C: int, H: int, W: int) -> torch.Tensor:
        """
        (B, num_patches, C*P*P) -> (B, C, H, W)
        """
        P = self.patch_size
        nH, nW = H // P, W // P
        x = x.reshape(-1, nH, nW, C, P, P)
        x = x.permute(0, 3, 1, 4, 2, 5)  # (B, C, nH, P, nW, P)
        x = x.reshape(-1, C, H, W)
        return x

    def forward(
        self,
        latent: torch.Tensor,   # (B, L, nP, D)
        H: int, W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            surface: (B, S_vars, H, W)
            atmosphere: (B, A_vars, C_levels, H, W)
        """
        B, L, nP, D = latent.shape

        # Perceiver decode: latent levels -> physical levels
        # (B*nP, L, D) -> (B*nP, C+1, D)
        latent_flat = latent.permute(0, 2, 1, 3).reshape(B * nP, L, D)
        level_q = self.level_queries.expand(B * nP, -1, -1)
        decoded = self.cross_attn(level_q, latent_flat)
        decoded = decoded + self.ffn(decoded)
        # (B*nP, C+1, D) -> (B, nP, C+1, D)
        decoded = decoded.reshape(B, nP, self.pressure_levels + 1, D)

        # Surface: first decoded level
        surf_decoded = decoded[:, :, 0, :]  # (B, nP, D)
        surf_patches = self.surface_head(surf_decoded)  # (B, nP, S*P*P)
        surface = self.unpatchify(surf_patches, self.surface_vars, H, W)

        # Atmosphere: remaining levels
        atmos_levels = []
        for lev in range(self.pressure_levels):
            atmos_decoded = decoded[:, :, lev + 1, :]  # (B, nP, D)
            atmos_patches = self.atmos_head(atmos_decoded)
            atmos_level = self.unpatchify(atmos_patches, self.atmos_vars, H, W)
            atmos_levels.append(atmos_level.unsqueeze(2))

        atmosphere = torch.cat(atmos_levels, dim=2)  # (B, A_vars, C_levels, H, W)

        return surface, atmosphere


# ============================================================
# 4. Complete Aurora Model
# ============================================================

class AuroraEarthModel(nn.Module):
    """
    Complete Aurora-inspired Earth Foundation Model.

    Architecture (from paper Fig. 1d):
    Inputs -> Encoder -> Swin Transformer Backbone -> Decoder -> Predictions

    The model takes two consecutive weather states (t-1, t)
    and predicts the next state (t+1), following the paper's
    autoregressive formulation.
    """
    def __init__(
        self,
        surface_vars: int = 4,
        atmos_vars: int = 5,
        pressure_levels: int = 6,
        latent_levels: int = 3,
        patch_size: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
        n_backbone_blocks: int = 6,
        window_size: int = 4,
    ):
        super().__init__()
        self.surface_vars = surface_vars
        self.atmos_vars = atmos_vars

        # Two time step inputs -> doubled channels
        self.encoder = AuroraEncoder(
            surface_vars=surface_vars * 2,  # t-1 and t concatenated
            atmos_vars=atmos_vars * 2,
            pressure_levels=pressure_levels,
            latent_levels=latent_levels,
            patch_size=patch_size,
            d_model=d_model,
            n_heads=n_heads,
        )

        self.backbone = SwinBackbone(
            d_model=d_model,
            n_blocks=n_backbone_blocks,
            n_heads=n_heads,
            window_size=window_size,
        )

        self.decoder = AuroraDecoder(
            surface_vars=surface_vars,
            atmos_vars=atmos_vars,
            pressure_levels=pressure_levels,
            latent_levels=latent_levels,
            patch_size=patch_size,
            d_model=d_model,
            n_heads=n_heads,
        )

    def forward(
        self,
        surface_t0: torch.Tensor,     # (B, S, H, W) at time t-1
        atmosphere_t0: torch.Tensor,   # (B, A, C, H, W) at time t-1
        surface_t1: torch.Tensor,      # (B, S, H, W) at time t
        atmosphere_t1: torch.Tensor,   # (B, A, C, H, W) at time t
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next time step given two previous states.
        Returns: (surface_pred, atmosphere_pred)
        """
        H, W = surface_t0.shape[-2], surface_t0.shape[-1]

        # Concatenate two time steps along variable dimension
        surface_in = torch.cat([surface_t0, surface_t1], dim=1)
        atmosphere_in = torch.cat([atmosphere_t0, atmosphere_t1], dim=1)

        # Encode -> Process -> Decode
        latent = self.encoder(surface_in, atmosphere_in)
        latent = self.backbone(latent)
        surface_pred, atmos_pred = self.decoder(latent, H, W)

        return surface_pred, atmos_pred

    def rollout(
        self,
        surface_t0: torch.Tensor,
        atmosphere_t0: torch.Tensor,
        surface_t1: torch.Tensor,
        atmosphere_t1: torch.Tensor,
        n_steps: int = 4,
    ) -> list:
        """
        Autoregressive rollout for multi-step prediction.
        Paper: "Forecasts for different lead times are generated by
        recursively feeding predictions back into the model as inputs."
        """
        predictions = []
        s0, a0 = surface_t0, atmosphere_t0
        s1, a1 = surface_t1, atmosphere_t1

        for _ in range(n_steps):
            with torch.no_grad():
                s_pred, a_pred = self.forward(s0, a0, s1, a1)
            predictions.append((s_pred, a_pred))
            s0, a0 = s1, a1
            s1, a1 = s_pred, a_pred

        return predictions

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# 5. Training utilities
# ============================================================

class WeatherDataset(torch.utils.data.Dataset):
    """
    Synthetic weather dataset for demo/testing.
    Generates physically-plausible weather patterns.
    """
    def __init__(self, n_samples: int = 200, H: int = 32, W: int = 64,
                 surface_vars: int = 4, atmos_vars: int = 5,
                 pressure_levels: int = 6):
        super().__init__()
        self.n_samples = n_samples
        self.H = H
        self.W = W
        self.surface_vars = surface_vars
        self.atmos_vars = atmos_vars
        self.pressure_levels = pressure_levels

        # Generate synthetic weather data with spatial correlations
        print(f"  Generating synthetic weather dataset ({n_samples} samples)...")
        self.data = self._generate_data()
        print(f"  Dataset ready.")

    def _generate_data(self):
        data = []
        for i in range(self.n_samples + 2):
            # Create spatially correlated fields
            surface = self._generate_weather_field(self.surface_vars)
            atmosphere = torch.zeros(self.atmos_vars, self.pressure_levels, self.H, self.W)
            for lev in range(self.pressure_levels):
                atmosphere[:, lev] = self._generate_weather_field(self.atmos_vars)
            data.append((surface, atmosphere))
        return data

    def _generate_weather_field(self, n_vars: int) -> torch.Tensor:
        """Generate spatially correlated random field (simplified)."""
        field = torch.randn(n_vars, self.H, self.W)
        # Apply spatial smoothing for realism
        kernel_size = 5
        padding = kernel_size // 2
        kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size ** 2)
        for v in range(n_vars):
            f = field[v:v+1].unsqueeze(0)
            for _ in range(3):  # Multiple passes for smoother fields
                f = F.conv2d(f, kernel, padding=padding)
            field[v] = f.squeeze()
        return field

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        s0, a0 = self.data[idx]
        s1, a1 = self.data[idx + 1]
        s2, a2 = self.data[idx + 2]  # target
        return s0, a0, s1, a1, s2, a2


def train_model(model, dataset, epochs=10, lr=1e-4, device='cpu'):
    """Training loop with MAE loss (as in Aurora paper)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

    model.train()
    model.to(device)
    history = []

    print(f"\n  Training Aurora model ({model.count_parameters():,} parameters)")
    print(f"  Device: {device}, Epochs: {epochs}, LR: {lr}")
    print("  " + "-" * 50)

    for epoch in range(epochs):
        total_loss = 0
        n_batches = 0

        for s0, a0, s1, a1, s2_target, a2_target in dataloader:
            s0, a0 = s0.to(device), a0.to(device)
            s1, a1 = s1.to(device), a1.to(device)
            s2_target = s2_target.to(device)
            a2_target = a2_target.to(device)

            s_pred, a_pred = model(s0, a0, s1, a1)

            # MAE loss (paper: "minimize next time step MAE")
            loss_surface = F.l1_loss(s_pred, s2_target)
            loss_atmos = F.l1_loss(a_pred, a2_target)
            loss = loss_surface + loss_atmos

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / n_batches
        history.append(avg_loss)
        print(f"  Epoch {epoch+1:>3d}/{epochs} | Loss: {avg_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    print("  " + "-" * 50)
    print(f"  Training complete! Final loss: {history[-1]:.6f}")
    return history


# ============================================================
# 6. Inference / Prediction
# ============================================================

# Weather variable definitions
SURFACE_VARS = ['2m Temperature', '10m U-Wind', '10m V-Wind', 'Mean Sea Level Pressure']
ATMOS_VARS = ['Geopotential', 'Temperature', 'U-Wind', 'V-Wind', 'Specific Humidity']
PRESSURE_LEVELS = [50, 100, 200, 500, 850, 1000]  # hPa


def create_demo_model(d_model=128, n_blocks=4):
    """Create a small demo model suitable for CPU."""
    model = AuroraEarthModel(
        surface_vars=4,
        atmos_vars=5,
        pressure_levels=6,
        latent_levels=3,
        patch_size=4,
        d_model=d_model,
        n_heads=4,
        n_backbone_blocks=n_blocks,
        window_size=4,
    )
    return model


if __name__ == '__main__':
    print("=" * 60)
    print("  Aurora-inspired Earth Foundation Model")
    print("  Based on: Bodnar et al., Nature 2025")
    print("=" * 60)

    # Create model
    model = create_demo_model(d_model=128, n_blocks=4)
    print(f"\n  Model parameters: {model.count_parameters():,}")

    # Create dataset
    dataset = WeatherDataset(n_samples=100, H=32, W=64)

    # Train
    history = train_model(model, dataset, epochs=5, lr=1e-4)

    # Save model
    torch.save(model.state_dict(), 'aurora_demo.pth')
    print("\n  Model saved: aurora_demo.pth")

    # Test inference
    print("\n  Running inference...")
    model.eval()
    s0, a0, s1, a1, s2, a2 = dataset[0]
    s_pred, a_pred = model(
        s0.unsqueeze(0), a0.unsqueeze(0),
        s1.unsqueeze(0), a1.unsqueeze(0),
    )
    print(f"  Surface prediction shape: {s_pred.shape}")
    print(f"  Atmosphere prediction shape: {a_pred.shape}")
    print(f"  Surface MAE: {F.l1_loss(s_pred, s2.unsqueeze(0)).item():.6f}")
    print("  Done!")
