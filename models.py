import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True, output_dim=768):
        super().__init__()

        vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)

        self.encoder = vit.encoder
        self.class_token = vit.class_token
        self.conv_proj = vit.conv_proj
        self.hidden_dim = vit.hidden_dim
        self.proj = nn.Linear(self.hidden_dim * 2, output_dim)

    def forward(self, x):
        x = self.conv_proj(x)                     # (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)          # (B, 196, 768)
        
        B = x.size(0)
        cls = self.class_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)            # (B, 197, 768)
        x = self.encoder(x)

        cls_feature = x[:, 0]                       # (B, 768)
        patch_tokens = x[:, 1:]                 # (B, 196, 768)
        mean = patch_tokens.mean(dim=1)         # (B, 768)

        cls_feature = torch.cat([cls_feature, mean], dim=1)
        cls_feature = self.proj(cls_feature)
        return cls_feature


class Expert(nn.Module):
    def __init__(self, in_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim * 4, in_dim)
        )
        self.ln = nn.LayerNorm(in_dim)

    def forward(self, x):
        return self.ln(self.net(x) + x)


class MoE(nn.Module):
    def __init__(self, in_dim, n_experts=16, top_k=2, dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.n_experts = n_experts
        self.top_k = top_k

        self.gate = nn.Linear(in_dim, n_experts)
        self.gate_noise = nn.Linear(in_dim, n_experts)

        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.xavier_uniform_(self.gate_noise.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.gate_noise.bias)

        self.experts = nn.ModuleList([
            Expert(in_dim, dropout=dropout)
            for _ in range(n_experts)
        ])

    def forward(self, x):
        B = x.size(0)
        gate_mean = self.gate(x)                          # (B, n_experts)
        gate_std = F.softplus(self.gate_noise(x))         # (B, n_experts)
        noise = torch.randn_like(gate_mean)

        H = gate_mean + noise * gate_std

        topk_val, topk_idx = torch.topk(H, self.top_k, dim=-1)  # (B, k)

        mask = torch.zeros_like(H, dtype=torch.bool)
        mask.scatter_(1, topk_idx, True)

        H_topk = H.masked_fill(~mask, float('-inf'))
        gate_w = F.softmax(H_topk, dim=-1)                # (B, n_experts)

        out_dim = self.in_dim
        expert_outs = x.new_zeros(B, self.n_experts, out_dim)

        for eid, expert in enumerate(self.experts):
            sel = mask[:, eid]                            # (B,)

            if sel.any():
                x_sel = x[sel]                            # (N_sel, in_dim)
                y_sel = expert(x_sel)                     # (N_sel, out_dim)
                expert_outs[sel, eid, :] = y_sel

        gate_w_exp = gate_w.unsqueeze(-1)                 # (B, n_experts, 1)
        out = (expert_outs * gate_w_exp).sum(dim=1)      # (B, out_dim)

        return out

class OCC_FAS_MoE(nn.Module):
    def __init__(self, pretrained=True, moe_experts=16, top_k=2, use_occ=False, dropout=0.1):
        
        super().__init__()
        self.backbone = ViTBackbone(pretrained=pretrained)
        self.hidden_dim = self.backbone.hidden_dim  
        self.use_occ = use_occ

        self.moe_live = MoE(in_dim=self.hidden_dim, n_experts=moe_experts, top_k=top_k, dropout=dropout)
        self.moe_spoof = MoE(in_dim=self.hidden_dim, n_experts=moe_experts, top_k=top_k, dropout=dropout)
        
        if use_occ:
            self.moe_locc = MoE(in_dim=self.hidden_dim, n_experts=moe_experts, top_k=top_k, dropout=dropout)
            self.moe_socc = MoE(in_dim=self.hidden_dim, n_experts=moe_experts, top_k=top_k, dropout=dropout)
            self.cls = nn.Sequential(
                nn.Linear(self.hidden_dim * 4, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_dim, 2)
            )
        else:
            self.cls = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_dim, 2)
            )
            

    def forward(self, images):
        
        features = self.backbone(images)  # (B, hidden_dim, 14, 14)
    
        out_live = self.moe_live(features)
        out_spoof = self.moe_spoof(features)

        out_locc = out_socc = None
        if self.use_occ:
            out_locc = self.moe_locc(features)
            out_socc = self.moe_socc(features)
            logits = self.cls(torch.cat([out_live, out_spoof, out_locc, out_socc], dim=1))
        else:
            logits = self.cls(torch.cat([out_live, out_spoof], dim=1))
        

        return {
            'out_live': out_live, 
            'out_spoof': out_spoof,
            'out_locc': out_locc,
            'out_socc': out_socc,
            'logits': logits
        }

if __name__ == '__main__':
    B, C, H, W = 2, 3, 224, 224
    images = torch.randn(B, C, H, W)

    model = OCC_FAS_MoE(pretrained=False)
    out = model(images)
    pass
