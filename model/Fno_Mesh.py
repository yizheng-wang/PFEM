import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
from model.Embedding import timestep_embedding
import numpy as np
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """
    2D Fourier layer
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(
                in_channels, out_channels, modes1, modes2, dtype=torch.cfloat
            )
        )

    def compl_mul2d(self, input, weights):
        # (B, in_c, kx, ky) x (in_c, out_c, kx, ky)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )

        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(
                x_ft[:, :, :self.modes1, :self.modes2],
                self.weight
            )

        x = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")
        return x


class FNO2DBlock(nn.Module):
    def __init__(self, hidden_dim, modes1, modes2, act='gelu'):
        super().__init__()
        self.spec = SpectralConv2d(hidden_dim, hidden_dim, modes1, modes2)
        self.w = nn.Conv2d(hidden_dim, hidden_dim, 1)

        if act == 'gelu':
            self.act = nn.GELU()
        elif act == 'silu':
            self.act = nn.SiLU()
        else:
            self.act = nn.ReLU()

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.spec(x) + self.w(x)
        return self.act(x)


class FNO2D(nn.Module):
    def __init__(
        self,
        space_dim=2,
        n_layers=4,
        n_hidden=256,
        modes1=16,
        modes2=16,
        fun_dim=1,
        out_dim=1,
        Time_Input=False,
        act='gelu',
        unified_pos=False,
        ref=8
    ):
        super().__init__()

        self.__name__ = "FNO_2D"
        self.n_hidden = n_hidden
        self.Time_Input = Time_Input
        self.unified_pos = unified_pos
        self.ref = ref

        # -------- input lifting --------
        in_dim = fun_dim + space_dim
        if unified_pos:
            in_dim = fun_dim + ref * ref

        self.fc0 = nn.Linear(in_dim, n_hidden)

        # -------- FNO layers --------
        self.blocks = nn.ModuleList([
            FNO2DBlock(n_hidden, modes1, modes2, act)
            for _ in range(n_layers)
        ])

        # -------- output projection --------
        self.fc1 = nn.Linear(n_hidden, n_hidden)
        self.fc2 = nn.Linear(n_hidden, out_dim)

        # -------- time embedding --------
        if Time_Input:
            self.time_fc = nn.Sequential(
                nn.Linear(n_hidden, n_hidden),
                nn.SiLU(),
                nn.Linear(n_hidden, n_hidden)
            )

        # -------- placeholder --------
        self.placeholder = nn.Parameter(
            (1.0 / n_hidden) * torch.rand(n_hidden)
        )

    # ---------------- unified position encoding ----------------
    def get_grid(self, x):
        """
        x: (B, N, 2)
        return: (B, N, ref*ref)
        """
        B, N, _ = x.shape
        gridx = torch.linspace(0, 1, self.ref, device=x.device)
        gridy = torch.linspace(0, 1, self.ref, device=x.device)
        gridx, gridy = torch.meshgrid(gridx, gridy, indexing='ij')
        grid_ref = torch.stack([gridx, gridy], dim=-1).reshape(-1, 2)  # (ref^2, 2)

        pos = torch.cdist(x, grid_ref[None].repeat(B, 1, 1))
        return pos

    # ---------------- forward ----------------
    def forward(self, x, fx, T=None, H=None, W=None):
        """
        x : (B, N, 2)
        fx: (B, N, fun_dim)
        H, W: grid resolution
        """

        if self.unified_pos:
            x_in = self.get_grid(x)
        else:
            x_in = x

        x_in = torch.cat([x_in, fx], dim=-1)
        x_in = self.fc0(x_in)
        x_in = x_in + self.placeholder[None, None, :]

        if self.Time_Input and T is not None:
            time_emb = timestep_embedding(T, self.n_hidden)
            time_emb = self.time_fc(time_emb)[:, None, :]
            x_in = x_in + time_emb

        # -------- reshape to grid --------
        assert H is not None and W is not None, "FNO requires structured grid (H, W)"
        x_in = x_in.reshape(x.shape[0], H, W, self.n_hidden).permute(0, 3, 1, 2)

        # -------- FNO layers --------
        for blk in self.blocks:
            x_in = blk(x_in)

        # -------- projection --------
        x_in = x_in.permute(0, 2, 3, 1)
        x_in = self.fc2(F.gelu(self.fc1(x_in)))

        return x_in.reshape(x.shape[0], H * W, -1)
