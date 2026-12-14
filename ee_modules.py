import torch
import torch.nn as nn
import torch.nn.functional as F


class HighFreqEarlyExitGate(nn.Module):
    def __init__(self, in_ch: int = 128, mid_ch: int = 48):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.hf_fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 3, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )

        self.spatial_head = nn.Sequential(
            nn.Conv2d(mid_ch, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )

        self.img_head = nn.Sequential(
            nn.Linear(mid_ch * 2 + 3, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(32, 1),
        )

    def forward(self, feat: torch.Tensor):
        x = self.reduce(feat)
        x_avg = self.avg_pool(x)
        x_hf_peak = self.max_pool(x) - x_avg
        x_hf_abs = torch.abs(x - x_avg)

        f = self.hf_fuse(torch.cat([x, x_hf_peak, x_hf_abs], dim=1))
        spatial_logit = self.spatial_head(f)

        s_max = F.adaptive_max_pool2d(spatial_logit, 1).flatten(1)
        s_local = F.adaptive_max_pool2d(self.avg_pool(spatial_logit), 1).flatten(1)
        s_avg = F.adaptive_avg_pool2d(spatial_logit, 1).flatten(1)

        f_max = F.adaptive_max_pool2d(f, 1).flatten(1)
        f_avg = F.adaptive_avg_pool2d(f, 1).flatten(1)

        fused_vec = torch.cat([s_max, s_local, s_avg, f_max, f_avg], dim=1)
        img_logit = self.img_head(fused_vec).squeeze(1)
        return img_logit, spatial_logit


class FrozenLayerWrapper(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        for p in self.layer.parameters():
            p.requires_grad = False
        self.layer.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.layer.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.layer(x)


class GGFELayer4Wrapper(nn.Module):
    def __init__(self, orig_l4: nn.Module, gate: HighFreqEarlyExitGate, channels: int = 128):
        super().__init__()
        self.orig_l4 = orig_l4
        self.gate = gate

        for p in self.orig_l4.parameters():
            p.requires_grad = False
        for p in self.gate.parameters():
            p.requires_grad = False
        self.orig_l4.eval()
        self.gate.eval()

        self.sp_proj = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, channels, kernel_size=1, bias=True),
        )
        self.alpha_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.orig_l4.eval()
        self.gate.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f4 = self.orig_l4(x)
            _, spatial_logit = self.gate(f4)
            sp_prob = torch.sigmoid(spatial_logit)

        sp_prob = sp_prob.to(f4.dtype)
        sp_feat = self.sp_proj(sp_prob)
        return f4 * (1.0 + self.alpha_bias * sp_prob) + self.beta_bias * sp_feat


class ASCResidualWrapper(nn.Module):
    def __init__(self, orig_layer: nn.Module, channels: int, k: int = 7):
        super().__init__()
        self.orig_layer = orig_layer
        pad = k // 2
        self.dw_h = nn.Conv2d(channels, channels, kernel_size=(1, k), padding=(0, pad), groups=channels, bias=False)
        self.dw_v = nn.Conv2d(channels, channels, kernel_size=(k, 1), padding=(pad, 0), groups=channels, bias=False)
        self.bn_dw = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gamma_bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.orig_layer(x)
        strip = self.act(self.bn_dw(self.dw_h(feat) + self.dw_v(feat)))
        delta = self.pw(strip)
        return feat + self.gamma_bias * delta


def copy_yolo_layer_attrs(wrapper: nn.Module, orig: nn.Module):
    wrapper.i = orig.i
    wrapper.f = orig.f
    wrapper.type = orig.type
    wrapper.np = sum(p.numel() for p in wrapper.parameters())
    return wrapper


def inject_ee_modules(model: nn.Module, gate_ckpt_path: str, use_ggfe: bool = True, use_asc: bool = False):
    for idx in range(4):
        orig = model.model[idx]
        model.model[idx] = copy_yolo_layer_attrs(FrozenLayerWrapper(orig), orig)

    if use_ggfe:
        ckpt = torch.load(gate_ckpt_path, map_location="cpu", weights_only=False)
        gate = HighFreqEarlyExitGate(in_ch=128, mid_ch=48)
        gate.load_state_dict(ckpt["gate_state_dict"])
        orig_l4 = model.model[4]
        model.model[4] = copy_yolo_layer_attrs(GGFELayer4Wrapper(orig_l4, gate, channels=128), orig_l4)
    else:
        orig_l4 = model.model[4]
        model.model[4] = copy_yolo_layer_attrs(FrozenLayerWrapper(orig_l4), orig_l4)

    if use_asc:
        for idx, ch in ((16, 64), (19, 128), (22, 256)):
            orig = model.model[idx]
            model.model[idx] = copy_yolo_layer_attrs(ASCResidualWrapper(orig, channels=ch, k=7), orig)

    return model
