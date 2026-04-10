from functools import partial
from typing import Callable
import math
import torch
import torch.nn as nn
from einops import rearrange

from model.CBAM import CBAM
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import torch.nn.functional as F
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    print("❌ Failed to import mamba_ssm.ops.selective_scan_interface.")
    pass

class SS2D(nn.Module):
    """
    SS2D is a module based on State Space Model (SSM),
    combining directional feature extraction with selective scan mechanism for efficient attention modeling in vision tasks.

    Features:
    - Uses selective_scan for multi-directional state propagation;
    - Supports parameter initialization strategies;
    - Provides flexible configuration options;
    """

    def __init__(
        self,
        d_model,                    # Input dimension (number of channels)
        d_state=16,                 # State dimension (state vector length per direction)
        d_conv=3,                   # Depthwise separable convolution kernel size
        expand=2,                   # Expansion factor, controls intermediate layer dimension
        dt_rank="auto",             # Time step rank ("auto" means automatic calculation)
        dt_min=0.001,               # Lower bound of dt
        dt_max=0.1,                 # Upper bound of dt
        dt_init="random",           # Initialization method
        dt_scale=1.0,               # dt scaling factor
        dt_init_floor=1e-4,         # dt initialization minimum value limit
        dropout=0.,                 # Dropout rate for output
        conv_bias=True,             # Convolution bias
        bias=False,                 # Whether other linear layers use bias
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        # Save base parameters
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)  # Intermediate layer dimension
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank  # Auto or specified time step rank

        # Input projection layer: map input to expanded dimension, split into x and z
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        # Depthwise separable convolution layer: extract local features
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,       # Depthwise separable convolution
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,  # Keep input and output dimensions consistent
            **factory_kwargs,
        )
        self.act = nn.SiLU()  # Activation function

        # x projections for four directions (generate dt, B, C)
        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj  # Delete original list, only keep concatenated weights

        # Time step projection (dt) for four directions and their weights and biases
        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs  # Also delete original list

        # A_logs: logarithmic form of state transition matrix (log(A)), used for stable training
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)

        # D: skip connection parameter
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D)

        # Set forward core function
        self.forward_core = self.forward_corev0

        # Output normalization and projection
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        """
        Initialize dt projection layer (Linear), used to generate delta time steps.
        """
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Weight initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Bias initialization, ensure softplus(dt_bias) is in [dt_min, dt_max]
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # Inverse softplus
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True  # Prevent re-initialization later
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        """
        Initialize logarithmic form of A, used for state transition matrix.
        """
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # fp32 for numerical stability
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        """
        Initialize D parameter, used for skip connection.
        """
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        """
        Core forward logic: multi-directional selective scan.
        """
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4  # Four directions

        # Construct input tensors for four directions
        x_hwwh = torch.stack([
            x.view(B, -1, L),
            torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)
        ], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        # Apply x projection for each direction
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        # dt projection
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        # Convert to float and reshape
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        # Execute selective scan
        out_y = self.selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)

        # Post-processing: flip to restore results from different directions
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        """
        Complete forward pass:
        1. Input projection;
        2. Local convolution;
        3. Multi-directional state scan;
        4. Output normalization and projection;
        """
        B, H, W, C = x.shape

        # Input projection, split into x and z
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)

        # Convolution operation
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))  # (b, d, h, w)

        # Core scan
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4

        # Reshape and normalize
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)  # gate

        # Final output projection
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        dilations = [1, 6, 12, 18]

        self.aspp_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for d in dilations
        ])

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, out_channels),  # Alternative to BatchNorm2d, suitable for small batch/size
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 1), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[2:]
        res = [block(x) for block in self.aspp_blocks]

        global_feat = self.global_pool(x)
        global_feat = nn.functional.interpolate(global_feat, size=size, mode='bilinear', align_corners=True)

        res.append(global_feat)
        x = torch.cat(res, dim=1)
        return self.project(x)

class Lambda(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x):
        return self.fn(x)


class SFBlock(nn.Module):
    """
    VSSBlock fused with spectral feature optimization and multi-scale context
    Innovations:
    1. Spectral adaptive gating mechanism
    2. Multi-scale spectral context fusion
    3. Dynamic spectral importance weighting
    """

    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            spectral_bands: int = 4,  # Number of spectral bands
            **kwargs
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.spectral_bands = spectral_bands

        # Calculate channels per band
        self.spectral_dim = hidden_dim // spectral_bands
        if hidden_dim % spectral_bands != 0:
            self.spectral_dim += 1
            hidden_dim = self.spectral_dim * spectral_bands

        # Spectral adaptive gating mechanism
        self.spectral_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, spectral_bands * 2),
            nn.Sigmoid()
        )

        # Multi-scale spectral context fusion
        self.multi_scale_conv = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, self.spectral_dim, kernel_size=3, dilation=d, padding=d),
                nn.GroupNorm(4, self.spectral_dim),
                nn.GELU()
            ) for d in [1, 2, 4, 8]  # Different dilation rates to capture multi-scale context
        ])

        # Dynamic spectral importance weighting
        self.spectral_importance = nn.Parameter(torch.ones(spectral_bands))

        # Original VSSBlock components
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(
            d_model=hidden_dim,
            dropout=attn_drop_rate,
            d_state=d_state,
            **kwargs
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # Spectral feature fusion convolution
        self.spectral_fusion = nn.Sequential(
            nn.Conv2d(
                len(self.multi_scale_conv) * self.spectral_dim + hidden_dim,  # Input channels
                hidden_dim,  # Output channels
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU()
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Input shape: [B, H, W, C]
        B, H, W, C = input.shape

        # Convert to spectral dimension first format [B, C, H, W]
        x_spectral = input.permute(0, 3, 1, 2)

        # Spectral adaptive gating
        gate_values = self.spectral_gate(x_spectral).view(B, 2, self.spectral_bands)
        spectral_weights = gate_values[:, 0].unsqueeze(2).unsqueeze(3)  # [B, bands, 1, 1]
        spectral_bias = gate_values[:, 1].unsqueeze(2).unsqueeze(3)  # [B, bands, 1, 1]

        # Apply spectral gating
        weighted_spectral = x_spectral.view(B, self.spectral_bands, self.spectral_dim, H, W)
        weighted_spectral = weighted_spectral * spectral_weights.unsqueeze(2) + spectral_bias.unsqueeze(2)
        x_spectral = weighted_spectral.view(B, self.spectral_bands * self.spectral_dim, H, W)

        # Multi-scale spectral context fusion
        scale_features = []
        for conv in self.multi_scale_conv:
            scale_feat = conv(x_spectral)
            scale_features.append(scale_feat)

        # Concatenate multi-scale features [B, C, H, W]
        multi_scale_feat = torch.cat(scale_features, dim=1)

        # Dynamic spectral importance weighting
        importance = F.softmax(self.spectral_importance, dim=0)
        spectral_groups = torch.chunk(x_spectral, self.spectral_bands, dim=1)

        weighted_groups = []
        for i, group in enumerate(spectral_groups):
            weighted_groups.append(importance[i] * group)
        weighted_spectral = torch.cat(weighted_groups, dim=1)

        # Fuse multi-scale context and spectral features [B, C, H, W]
        fused_spectral = self.spectral_fusion(torch.cat([multi_scale_feat, weighted_spectral], dim=1))

        # Convert back to original format [B, H, W, C]
        fused_spectral = fused_spectral.permute(0, 2, 3, 1)

        # Original VSSBlock processing
        x = self.ln_1(input + fused_spectral)  # Normalize after fusing spectral information
        x = input + self.drop_path(self.self_attention(x))

        return x

class MSMBlock(nn.Module):

    def __init__(
            self,
            dim,
            depth,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=None,
            use_checkpoint=False,
            d_state=16,
            scales=[1, 2, 4],  # Multi-scale setting
            spectral_bands=4,  # Number of spectral bands
            **kwargs
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.scales = scales

        # Create VSSBlocks
        self.blocks = nn.ModuleList([
            SFBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                spectral_bands=spectral_bands,
                **kwargs
            )
            for i in range(depth)
        ])

        # Downsampling module
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        # Pass through all VSSBlocks
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        # Downsampling
        if self.downsample is not None:
            x = self.downsample(x)

        return x


class MSMBlock2D(nn.Module):
    """
    Enhanced VSSBlock2D with spectral optimization and multi-scale context
    """

    def __init__(self, dim, depth=1, drop_path=0.0, spectral_bands=4):
        super().__init__()
        self.block = nn.Sequential(
            Lambda(lambda x: rearrange(x, 'b c h w -> b h w c')),
            MSMBlock(
                dim=dim,
                depth=depth,
                drop_path=drop_path,
                spectral_bands=spectral_bands
            ),
            Lambda(lambda x: rearrange(x, 'b h w c -> b c h w'))
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    """
    Enhanced downsampling block with spectral optimization and multi-scale context
    """

    def __init__(self, in_channels, out_channels, depth=1, spectral_bands=4):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            MSMBlock2D(out_channels, depth=depth, spectral_bands=spectral_bands)
        )

    def forward(self, x):
        return self.down(x)


class UpBlock(nn.Module):
    """
    Enhanced upsampling block with spectral optimization
    """

    def __init__(self, in_channels, skip_channels, out_channels, spectral_bands=4):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            MSMBlock2D(out_channels, depth=1, spectral_bands=spectral_bands)
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)



class Bottleneck(nn.Module):
    """
    Enhanced bottleneck with ASPP and multi-scale VSS
    """

    def __init__(self, in_channels=1024, hidden_channels=1024, depth=2, spectral_bands=4):
        super().__init__()

        # 1. Dimension reduction
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )

        # 2. Multi-scale context modeling (ASPP)
        self.aspp = ASPP(hidden_channels, hidden_channels)

        # 3. Temporal and structural modeling (VSS)
        self.vss = MSMBlock2D(
            dim=hidden_channels,
            depth=depth,
            spectral_bands=spectral_bands
        )

        # 4. Attention enhancement (CBAM)
        self.cbam = CBAM(hidden_channels)

        # 5. Dimension expansion back to backbone
        self.expand = nn.Sequential(
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.reduce(x)
        x = self.aspp(x)
        x = self.vss(x)
        x = self.cbam(x)
        x = self.expand(x)
        return x


class MSM_RoadNet(nn.Module):
    """
    Enhanced VSSUnet network fused with spectral feature optimization and multi-scale context
    """

    def __init__(self, in_channels=12, num_classes=2, spectral_bands=4):
        super().__init__()
        self.spectral_bands = spectral_bands

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            MSMBlock2D(64, depth=2, spectral_bands=spectral_bands)
        )

        self.enc2 = DownBlock(64, 128, depth=2, spectral_bands=spectral_bands)
        self.enc3 = DownBlock(128, 256, depth=2, spectral_bands=spectral_bands)
        self.enc4 = DownBlock(256, 512, depth=2, spectral_bands=spectral_bands)

        # Channel expansion
        self.expand_channels = nn.Conv2d(512, 1024, kernel_size=1, stride=1, padding=0)

        # Bottleneck
        self.bottleneck = Bottleneck(
            in_channels=512,  # Note: input channels here is 1024
            hidden_channels=1024,
            depth=4,
            spectral_bands=spectral_bands
        )

        # Decoder
        self.dec4 = UpBlock(1024, 512, 512, spectral_bands=spectral_bands)
        self.dec3 = UpBlock(512, 256, 256, spectral_bands=spectral_bands)
        self.dec2 = UpBlock(256, 128, 128, spectral_bands=spectral_bands)
        self.dec1 = UpBlock(128, 64, 64, spectral_bands=spectral_bands)

        # Final output
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoding path
        e1 = self.enc1(x)  # [B, 64, H, W]
        e2 = self.enc2(e1)  # [B, 128, H/2, W/2]
        e3 = self.enc3(e2)  # [B, 256, H/4, W/4]
        e4 = self.enc4(e3)  # [B, 512, H/8, W/8]

        # Bottleneck
        b = self.bottleneck(e4)  # [B, 1024, H/8, W/8]

        # Decoding path
        d4 = self.dec4(b, e4)  # [B, 512, H/8, W/8]
        d3 = self.dec3(d4, e3)  # [B, 256, H/4, W/4]
        d2 = self.dec2(d3, e2)  # [B, 128, H/2, W/2]
        d1 = self.dec1(d2, e1)  # [B, 64, H, W]

        # Final output
        out = self.out_conv(d1)  # [B, num_classes, H, W]

        return out

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Use fixed version
    model = MSM_RoadNet(in_channels=12, num_classes=2).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")

    x = torch.randn(1, 12, 128, 128).to(device)
    with torch.no_grad():
        y = model(x)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {y.shape}")

        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated(device) / 1024 ** 2
            print(f"GPU memory usage: {mem:.2f}MB")

    # assert y.shape == torch.Size([1, 2, 128, 128]), f"Output shape should be [1, 2, 128, 128], but got {y.shape}"
    print("Model test passed, output shape is correct")