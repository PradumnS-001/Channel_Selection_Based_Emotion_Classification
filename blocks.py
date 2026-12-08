import torch
from torch import nn
import torch.nn.functional as F
import math

class ModelEMA:
    def __init__(self, model:nn.Module, decay=0.99):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.backup = {}

    @torch.no_grad()
    def update(self, model:nn.Module):
        state_dict = model.state_dict()
        for name in self.shadow:
            if self.shadow[name].dtype.is_floating_point:
                self.shadow[name].copy_(
                    self.decay * self.shadow[name] + (1.0 - self.decay) * state_dict[name]
                )
            else:
                self.shadow[name].copy_(state_dict[name])

    @torch.no_grad()
    def apply_shadow(self, model:nn.Module):
        """Backs up online weights and loads EMA weights for validation."""
        self.backup = {k: v.clone().detach() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def restore(self, model:nn.Module):
        """Restores the original online weights to resume training."""
        if not self.backup:
            raise RuntimeError("Cannot restore weights without calling apply_shadow first.")
        model.load_state_dict(self.backup, strict=True)
        self.backup = {}
        
def RoPE(x:torch.Tensor, base:float=1000.0, M=None)->torch.Tensor:
    """Expects ..., D, L, Returns ..., D, L"""
    
    D = x.shape[-2]; L = x.shape[-1]
    x_odd = x[...,::2,:]; x_even = x[...,1::2,:]
    
    if M is None:
        
        base = (base ** (-2 * torch.arange(0, D//2, device=x.device, dtype=torch.float32) / D)).unsqueeze(-1)
        idx = torch.arange(0,L, device=x.device, dtype=torch.float32).unsqueeze(0)
        angle = base * idx
        Mc = torch.cos(angle).to(x.dtype)
        Ms = torch.sin(angle).to(x.dtype)
        
    else:
        Mc = M[0]; Ms = M[1]
    
    out_odd = x_odd * Mc - x_even * Ms
    out_even = x_odd * Ms + x_even * Mc
    out = torch.stack([out_odd, out_even], dim=-2).flatten(-3, -2)
    return out, (0 if M else [Mc,Ms])

class Transformer(nn.Module):
    """
    Expects Size ..., L,D
    D should be a multiple of 4
    """
    
    def __init__(self, model_dim, register_count:int=6, drop_p:float=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.D = model_dim
        self.register_count = register_count
        self.K = nn.Linear(self.D, self.D//2)
        self.Q = nn.Linear(self.D, self.D//2)
        self.V = nn.Linear(self.D, self.D)
        self.mlp = nn.Sequential(
            nn.Linear(self.D, 2*self.D),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(2*self.D, 2*self.D),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(2*self.D, self.D),
            nn.Dropout(drop_p)
        )
        self.project = nn.Linear(model_dim,model_dim)
        self.n1 = nn.RMSNorm(model_dim)
        self.n2 = nn.RMSNorm(model_dim)
        self.M = None
        
    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        if self.register_count > 0:
            seq, rtk = x[..., :-self.register_count, :].mT, x[..., -self.register_count:, :]
        else:
            seq, rtk = x.mT, None

        if (
            self.M is None
            or self.M[0].shape[-1] != seq.shape[-1]
            or self.M[0].device != seq.device
            or self.M[0].dtype != seq.dtype
        ):
            self.M = None

        seq, m = RoPE(seq, M=self.M)
        if self.M is None:
            self.M = m

        return torch.cat([seq.mT, rtk], dim=-2) if rtk is not None else seq.mT
        
    def forward(self, x:torch.Tensor):
        
        y = self.n1(x)
        values = self.V(y)
        keys = self.K(y)
        queries = self.Q(y)
        keys = self._apply_rope(keys)
        queries = self._apply_rope(queries)
        weights = F.softmax(queries @ keys.mT / math.sqrt(self.D//2 + 1e-9), dim=-1)
        x = x + self.project(weights @ values)
        return x + self.mlp(self.n2(x))
    
class RMSTransposeNorm(nn.RMSNorm):
    
    def __init__(self, normalized_shape, eps = 1e-8, elementwise_affine = True, device=None, dtype=None):
        super().__init__(normalized_shape, eps, elementwise_affine, device, dtype)
        
    def forward(self, x):
        return super().forward(x.mT).mT
    
class MobileNetV2Block(nn.Module):
    
    def __init__(self, D:int, kernel:int,*args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.network = nn.Sequential(
            RMSTransposeNorm(D),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=D, out_channels=2*D, kernel_size=1),
            RMSTransposeNorm(2*D),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=2*D, out_channels=2*D, kernel_size=kernel,padding=kernel // 2, padding_mode='reflect', groups=2*D),
            RMSTransposeNorm(2*D),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=2*D, out_channels=D, kernel_size=1)
        )
        
    def forward(self, x):
        return x + self.network(x)
    
class LocalCNN(nn.Module):
    
    def __init__(self, electrodes:int, out_channels:int = 48, drop_p:float=0.1, use_mob_block:bool=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cnn = nn.Sequential(
            
            nn.Conv1d(in_channels=electrodes,out_channels=8*electrodes,kernel_size=17, groups=electrodes),
            nn.LeakyReLU(negative_slope=0.1,inplace=True),
            nn.Conv1d(in_channels=8*electrodes, out_channels=32,kernel_size=1),
            MobileNetV2Block(32, 5)if use_mob_block else nn.Identity(),
            
            RMSTransposeNorm(32),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=32, out_channels=48, kernel_size=5, stride=4),
            nn.Dropout1d(drop_p),
            MobileNetV2Block(48, 5)if use_mob_block else nn.Identity(),
            
            RMSTransposeNorm(48),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=48, out_channels=64, kernel_size=5, stride=4),
            nn.Dropout1d(drop_p),
            MobileNetV2Block(64, 5)if use_mob_block else nn.Identity(),
            
            RMSTransposeNorm(64),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv1d(in_channels=64, out_channels=out_channels, kernel_size=5, stride=4)
        )
        
    def forward(self, x): return self.cnn(x)

class convTransEnc(nn.Module):
    """Expects x to be ...C,L and b to be ...,C,L"""
    
    def __init__(self, in_dim:int, out_dim:int, mdim:int = 48, register_count:int = 6, use_mob_block:bool=True, subtract_baseline = 'gate', p_drop:float=0.1,*args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.mdim = mdim
        self.subtract_baseline = subtract_baseline
        
        if subtract_baseline == 'gate':
            self.gamma = nn.Parameter(0.1 * torch.randn(1,1,mdim).abs())
            self.Wm = nn.Linear(mdim,mdim)
            self.Wb = nn.Linear(mdim,mdim)
            
        self.local_cnn = LocalCNN(out_channels=mdim, electrodes=in_dim, use_mob_block=use_mob_block, drop_p=p_drop)
        self.t1 = Transformer(model_dim=mdim, register_count = register_count, drop_p=p_drop)
        self.t2 = Transformer(model_dim=mdim, register_count = register_count, drop_p=p_drop)
        self.t3 = Transformer(model_dim=mdim, register_count = register_count, drop_p=p_drop)
        
        self.register_tokens = nn.Parameter(0.1 * torch.randn(1,register_count,mdim))
        self.register_count = register_count
        self.learnable_weight = nn.Sequential(
            nn.Linear(mdim, 2*mdim),
            nn.RMSNorm(2*mdim),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Linear(2*mdim, mdim)
        )
        self.V = nn.Linear(mdim,mdim)
        self.head = nn.Sequential(
            nn.Dropout(p_drop),
            nn.Linear(mdim,out_dim),
        )
        
    def forward(self,x:torch.Tensor, b:torch.Tensor=None):
        
        g = self.local_cnn(x).mT
        if self.subtract_baseline and self.subtract_baseline != 'none' and b is not None:
            bmean = self.local_cnn(b).mean(dim=-1, keepdim=True).mT
            g = g - (self.gamma * torch.sigmoid(self.Wm(g) + self.Wb(bmean)) * bmean if self.subtract_baseline == 'gate' else bmean)
            
        register_tokens = self.register_tokens.expand(*g.shape[:-2], -1, -1)
        g = torch.cat([g,register_tokens],dim=-2)
        g = self.t3(self.t2(self.t1(g)))
        if self.register_count > 0: g = g[...,:-self.register_count,:]
        return self.head((torch.softmax(self.learnable_weight(g), dim=-2) * self.V(g)).sum(dim=-2))