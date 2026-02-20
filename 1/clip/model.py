### CLIP source code from OpenAI:
# https://github.com/openai/CLIP/blob/main/clip/clip.py

from collections import OrderedDict
from typing import Tuple, Union
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x, return_each_tokens=False):
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x, key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )
        if return_each_tokens:
            return x
        else:
            return x[0]


class ModifiedResNet(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.avgpool = nn.AvgPool2d(2)
        self.relu = nn.ReLU(inplace=True)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x, return_each_tokens=False):
        def stem(x):
            for conv, bn in [(self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)]:
                x = self.relu(bn(conv(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x, return_each_tokens)

        return x


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask
        self.mh_sod = None
        self.use_mh_sod = False

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        
        if self.use_mh_sod and self.mh_sod is not None:
            # Manual Attention Implementation to hook before out_proj
            # x: [L, B, D]
            L, B, D = x.shape
            attn = self.attn # nn.MultiheadAttention
            num_heads = attn.num_heads
            head_dim = D // num_heads
            scale = head_dim ** -0.5
            
            # Linear Projections
            # in_proj_weight: [3*D, D]
            q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
            
            # Reshape for Multihead: [L, B, D] -> [L, B*H, HeadDim] -> Transpose for BMM -> [B*H, L, HeadDim]
            q = q.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
            k = k.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
            v = v.contiguous().view(L, B * num_heads, head_dim).transpose(0, 1)
            
            # Attention Scores
            attn_output_weights = torch.bmm(q, k.transpose(1, 2)) * scale
            # Masking
            if self.attn_mask is not None:
                attn_output_weights += self.attn_mask
            
            attn_output_weights = F.softmax(attn_output_weights, dim=-1)
            # Output: [B*H, L, HeadDim]
            attn_output = torch.bmm(attn_output_weights, v)
            
            # --- Hook: MultiHeadSubspaceOD ---
            # Input required: [B, N, H, D_head] (N=L)
            # Current: [B*H, L, HeadDim]
            # Reshape to [B, H, L, HeadDim] -> Permute to [B, L, H, HeadDim]
            attn_output = attn_output.view(B, num_heads, L, head_dim).permute(0, 2, 1, 3)
            
            # Apply MH-SOD
            # attn_output comes back as [B, L, H*HeadDim]
            attn_output = self.mh_sod(attn_output)
            
            # Output Projection
            # attn_output: [B, L, D] -> Permute to [L, B, D] for Linear
            attn_output = attn_output.permute(1, 0, 2)
            attn_output = attn.out_proj(attn_output)
            
            return attn_output, attn_output_weights
        else:
            return self.attn(x, x, x, need_weights=True, attn_mask=self.attn_mask, average_attn_weights=False)

    def forward(self, x: torch.Tensor):
        attn_res, attn_weight = self.attention(self.ln_1(x))
        x = x + attn_res
        x = x + self.mlp(self.ln_2(x))
        return x, attn_weight


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor, return_each_attn_weights=False):
        attn_weights_list = []  # save attn_weight at each layer if needed

        for blk in self.resblocks:
            # decouple ResidualAttentionBlock output
            x, attn_weight = blk(x)
            if return_each_attn_weights:
                attn_weights_list.append(attn_weight)

        if return_each_attn_weights:
            return x, attn_weights_list
        else:
            return x
    

class MultiHeadSubspaceOD(nn.Module):
    def __init__(self, energy_thd=0.95):
        super().__init__()
        self.energy_thd = energy_thd

    def get_multi_head_bd_score(self, x):
        """
        Step 1: 多头并行计算 BD Score
        x: [B, N, H, D]
        Return: total_bd_score [B, N]
        """
        B, N, H, D = x.shape
        # 变换维度以便并行计算所有头和Batch的距离矩阵
        # [B, N, H, D] -> [B, H, N, D] -> [B*H, N, D]
        x_flat = x.permute(0, 2, 1, 3).reshape(B * H, N, D)
        
        # 计算欧氏距离矩阵 [B*H, N, N]
        # distinct metrics for each head
        dist_matrix = torch.cdist(x_flat, x_flat, p=2)
        
        # 计算局部比例 (Local Proportion)
        # 对每一行进行排序，得到每个元素在行内的排名 (0 to N-1)
        ranks_local = torch.argsort(torch.argsort(dist_matrix, dim=-1), dim=-1).float()
        A_local = (ranks_local + 1) / N
        
        # 计算全局比例 (Global Proportion)
        # 将距离矩阵展平，计算全局排名
        dist_flat = dist_matrix.view(B * H, -1) # [B*H, N*N]
        ranks_global = torch.argsort(torch.argsort(dist_flat, dim=-1), dim=-1).float()
        A_global = (ranks_global + 1) / (N * N)
        A_global = A_global.view(B * H, N, N)
        
        # 计算单头 BD Score [B*H, N]
        # Formula: sum((A_local - A_global)^2) / N
        bd_score_head = ((A_local - A_global) ** 2).mean(dim=-1)
        
        # 恢复维度 [B, H, N]
        bd_score_head = bd_score_head.view(B, H, N)
        
        # 总分汇总 [B, N]
        total_bd_score = bd_score_head.sum(dim=1)
        
        return total_bd_score

    def otsu_threshold(self, scores):
        """
        Otsu 阈值计算 (支持 Batch 处理或单样本循环)
        scores: [N]
        """
        device = scores.device
        # 排序
        scores_sorted, _ = torch.sort(scores)
        n = scores.numel()
        if n < 2: return scores.max() + 1.0
        
        # 既然要求在Tensor上计算，我们使用累积矩的方法
        ks = torch.arange(n - 1, device=device)
        cumsum = torch.cumsum(scores_sorted, dim=0)
        total_sum = cumsum[-1]
        
        # w0: 背景像素比例 (1..n-1) / n
        w0 = (ks + 1).float() / n
        w1 = 1.0 - w0
        
        # mu0: 背景平均值
        mu0 = cumsum[:-1] / (ks + 1)
        # mu1: 前景平均值
        mu1 = (total_sum - cumsum[:-1]) / (n - (ks + 1))
        
        # 类间方差
        sigma_b = w0 * w1 * ((mu0 - mu1) ** 2)
        
        best_idx = torch.argmax(sigma_b)
        return scores_sorted[best_idx]

    def forward(self, x):
        """
        Pipeline Implementation
        Input: [B, N, H, D] (Hooked before W^O)
        Output: [B, N, H*D] (Concatenated projected features)
        """
        B, N, H, D = x.shape
        x_out = torch.zeros(B, N, H, D, device=x.device, dtype=x.dtype)
        
        # --- Step 1: BD Score & Otsu ---
        total_bd_scores = self.get_multi_head_bd_score(x) # [B, N]
        
        # 生成 Mask 并进行投影
        for b in range(B):
            scores = total_bd_scores[b]
            threshold = self.otsu_threshold(scores)
            
            # Outlier Mask (True for Outlier, False for Normal)
            # 只有 Normal 点用于构建子空间
            outlier_mask = scores > threshold
            normal_mask = ~outlier_mask
            
            # 获取当前样本的所有头数据 [H, N, D]
            x_b = x[b].permute(1, 0, 2) # [H, N, D]
            
            # --- Step 2: Multi-Head PCA (SVD) ---
            # 选取纯净点
            if normal_mask.sum() < 2: 
                # 极端情况：几乎没有 Normal 点
                x_inliers = x_b.double()
            else:
                x_inliers = x_b[:, normal_mask, :].double()
            
            # 中心化
            mu = x_inliers.mean(dim=1, keepdim=True) # [H, 1, D]
            x_inliers_centered = x_inliers - mu
            
            # 并行 SVD (Batch SVD over H)
            try:
                # full_matrices=False -> U:[H, N_in, K], S:[H, K], Vh:[H, K, D]
                U, S, Vh = torch.linalg.svd(x_inliers_centered, full_matrices=False)
            except RuntimeError:
                x_out[b] = x[b]
                continue
                
            # --- Step 3: Projection & Reconstruction ---
            energy = S ** 2
            energy_sum = energy.sum(dim=1, keepdim=True)
            energy_ratio = torch.cumsum(energy, dim=1) / energy_sum
            
            # Construct Projection Matrices for each head
            P_matrices = []
            for h_idx in range(H):
                ratios = energy_ratio[h_idx]
                valid_k = (ratios > self.energy_thd).nonzero()
                if len(valid_k) > 0:
                    k = valid_k[0].item() + 1
                else:
                    k = len(ratios)
                
                Vk = Vh[h_idx, :k, :] # [k, D]
                P = Vk.T @ Vk # [D, D]
                P_matrices.append(P)
                
            P_matrices = torch.stack(P_matrices) # [H, D, D]
            
            # Project all tokens
            x_b_centered = x_b.double() - mu
            x_b_proj_centered = torch.bmm(x_b_centered, P_matrices.double())
            x_b_proj = x_b_proj_centered + mu
            
            x_out[b] = x_b_proj.to(x.dtype).permute(1, 0, 2) # [N, H, D]

        # 最终输出: 拼接回 [B, N, H*D]
        return x_out.reshape(B, N, H * D)

class VisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.width = width
        self.heads = heads
        self.res_cls = 0.3
        self.res_scale = 5.0
        self.thres = 0.4
        self.cross_s = 3
        self.cross_e = 10
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
        self.purify = True  # whether to use outlier detection and feature purification
        
        # Hyperparameters for SOD
        self.sod_energy_thd = 0.85
        self.sod_outlier_ratio = 0.8
        self.sod_k_min = 3
        self.sod_proj_mode = 'all' # 'all' or 'selective'
        self.sod_method = 'otsu' # 'otsu', 'mad', 'iqr', 'knee'
        self.mh_sod = MultiHeadSubspaceOD()

    def sod_spr(self, x):
        """
        Subspace Orthogonal Detection (SOD) & Subspace Projection Recovery (SPR)
        x: [B, N, d]
        """
        B, N, d = x.shape
        # Ensure we don't modify the input tensor in-place
        x_purified = x.clone()
        
        outlier_masks = []
        
        # Iterate over batch because SVD optimal k might differ per image
        for i in range(B):
            # Use float64 for numerical stability during SVD
            xi = x[i].double() # [N, d]
            
            # 1. Centering
            mu = xi.mean(dim=0, keepdim=True)
            xi_centered = xi - mu
            
            # 2. SVD
            try:
                # full_matrices=False -> U:[N, K], S:[K], Vh:[K, d]
                U, S, Vh = torch.linalg.svd(xi_centered, full_matrices=False)
            except RuntimeError:
                # Fallback to original features if SVD fails
                outlier_masks.append(torch.zeros(N, dtype=torch.bool, device=x.device))
                continue 
                
            # 3. Adaptive k (Cumulative Energy Ratio)
            # Switch to Energy Ratio for k to handle CLIP's anisotropy
            energy = S**2
            energy_ratio = torch.cumsum(energy, dim=0) / torch.sum(energy, dim=0)
            
            # Find the first index where cumulative energy exceeds threshold
            k_indices = (energy_ratio > self.sod_energy_thd).nonzero(as_tuple=True)[0]
            if len(k_indices) > 0:
                k = k_indices[0].item() + 1
            else:
                k = len(S)
            k = max(k, self.sod_k_min) 
            
            # 4. Subspace Construction
            # Vh is V^T. Top k rows are top k eigenvectors.
            Vk = Vh[:k, :] # [k, d]
            
            # 5. Orthogonal Projection
            # xi_centered: [N, d], Vk.T: [d, k]
            # Proj = xi_centered @ Vk.T @ Vk
            xi_proj_centered = xi_centered @ Vk.T @ Vk
            
            # 6. Reconstruction
            xi_proj = xi_proj_centered + mu
            
            # 7. Residual Calculation
            # e = ||X - X_proj||^2
            e = torch.norm(xi - xi_proj, dim=-1)**2
            
            # 8. Projection Energy
            # p = ||X_proj||^2
            p = torch.norm(xi_proj, dim=-1)**2
            
            # 9. Detection & Recovery
            # If residual energy > ratio * projection energy
            outlier_mask = e > self.sod_outlier_ratio * p 
            outlier_masks.append(outlier_mask)
            
            # Replace outliers
            # Cast back to original dtype (float16/float32)
            xi_proj = xi_proj.to(x.dtype)
            if self.sod_proj_mode == 'all':
                x_purified[i] = xi_proj
            else:
                x_purified[i, outlier_mask] = xi_proj[outlier_mask]
            
        return x_purified, torch.stack(outlier_masks)

    def get_bd_score(self, x):
        # x: [N, d]
        N = x.shape[0]
        x = x.float()
        D = torch.cdist(x, x, p=2)
        
        ranks_local = torch.argsort(torch.argsort(D, dim=1), dim=1).float()
        A_local = (ranks_local + 1) / N
        
        D_flat = D.view(-1)
        ranks_global = torch.argsort(torch.argsort(D_flat)).float()
        A_global = (ranks_global + 1) / (N * N)
        A_global = A_global.view(N, N)
        
        bd = ((A_local - A_global) ** 2).mean(dim=1)
        return bd

    def otsu_threshold(self, scores):
        device = scores.device
        scores_sorted, _ = torch.sort(scores)
        n = scores.numel()
        if n < 2: return scores.max() + 1.0
        
        ks = torch.arange(n - 1, device=device)
        cumsum = torch.cumsum(scores_sorted, dim=0)
        
        w0 = (ks + 1).float() / n
        w1 = 1.0 - w0
        mu0 = cumsum[:-1] / (ks + 1)
        mu1 = (cumsum[-1] - cumsum[:-1]) / (n - (ks + 1))
        sigma_b = w0 * w1 * ((mu0 - mu1) ** 2)
        
        best_idx = torch.argmax(sigma_b)
        return scores_sorted[best_idx]

    def mad_threshold(self, scores, k=3.0, constant=1.4826):
        median = torch.median(scores)
        diff = torch.abs(scores - median)
        mad = torch.median(diff)
        return median + k * constant * mad

    def iqr_threshold(self, scores, k=1.5):
        q1 = torch.quantile(scores, 0.25)
        q3 = torch.quantile(scores, 0.75)
        iqr = q3 - q1
        return q3 + k * iqr

    def knee_threshold(self, scores):
        # Geometric method (Kneedle algorithm simplified)
        # 1. Sort descending
        sorted_scores, indices = torch.sort(scores, descending=True)
        n = len(scores)
        if n < 3: return scores.max() + 1.0 # Not enough points
        
        # 2. Coordinates
        x = torch.arange(n, device=scores.device, dtype=scores.dtype)
        y = sorted_scores
        
        # 3. Normalize to [0, 1]
        if y.max() == y.min(): return y.max() + 1.0
        x_norm = (x - x.min()) / (x.max() - x.min())
        y_norm = (y - y.min()) / (y.max() - y.min())
        
        # 4. Line from start to end (in normalized coords)
        # Point A: (0, y_norm[0]), Point B: (1, y_norm[-1])
        # Since sorted descending, y_norm[0] is 1.0, y_norm[-1] is 0.0 usually (if normalized strictly)
        # But we normalize by (val - min) / (max - min)
        # max is y[0], min is y[-1]
        # so y_norm[0] = 1.0, y_norm[-1] = 0.0
        # Line from (0, 1) to (1, 0)
        
        # Distance from point (x0, y0) to line passing through P1(x1, y1) and P2(x2, y2)
        # Dist = |(y2-y1)x0 - (x2-x1)y0 + x2y1 - y2x1| / sqrt((y2-y1)^2 + (x2-x1)^2)
        
        # Here P1=(0,1), P2=(1,0) (normalized x is 0..1, y is 1..0)
        # x varies 0..N-1 mapped to 0..1
        # x_norm = x / (N-1)
        
        x1, y1 = 0.0, 1.0
        x2, y2 = 1.0, 0.0
        
        numerator = torch.abs((y2 - y1) * x_norm - (x2 - x1) * y_norm + x2 * y1 - y2 * x1)
        denominator = torch.sqrt(torch.tensor((y2 - y1)**2 + (x2 - x1)**2, device=scores.device))
        distances = numerator / denominator
        
        knee_idx = torch.argmax(distances)
        return sorted_scores[knee_idx]

    def subspace_od(self, x):
        """
        Subspace Outlier Detection with BD Score + Thresholding + SVD
        """
        B, N, d = x.shape
        x_purified = x.clone()
        outlier_masks = []
        
        for i in range(B):
            xi = x[i]
            bd_scores = self.get_bd_score(xi)
            
            # Select thresholding method
            if self.sod_method == 'otsu':
                thresh = self.otsu_threshold(bd_scores)
            elif self.sod_method == 'mad':
                thresh = self.mad_threshold(bd_scores)
            elif self.sod_method == 'iqr':
                thresh = self.iqr_threshold(bd_scores)
            elif self.sod_method == 'knee':
                thresh = self.knee_threshold(bd_scores)
            else:
                thresh = self.otsu_threshold(bd_scores) # Default
                
            outlier_mask = bd_scores > thresh
            outlier_masks.append(outlier_mask)
            
            # SVD on Inliers
            if outlier_mask.all():
                xi_inliers = xi.double()
            elif (~outlier_mask).all():
                xi_inliers = xi.double()
            else:
                xi_inliers = xi[~outlier_mask].double()
            
            mu = xi_inliers.mean(dim=0, keepdim=True)
            xi_centered = xi.double() - mu 
            xi_inliers_centered = xi_inliers - mu
            
            try:
                U, S, Vh = torch.linalg.svd(xi_inliers_centered, full_matrices=False)
            except RuntimeError:
                continue

            energy = S**2
            energy_ratio = torch.cumsum(energy, dim=0) / torch.sum(energy, dim=0)
            k_indices = (energy_ratio > self.sod_energy_thd).nonzero(as_tuple=True)[0]
            if len(k_indices) > 0:
                k = k_indices[0].item() + 1
            else:
                k = len(S)
            k = max(k, self.sod_k_min)
            
            Vk = Vh[:k, :]
            xi_proj_centered = xi_centered @ Vk.T @ Vk
            xi_proj = xi_proj_centered + mu
            
            xi_proj = xi_proj.to(x.dtype)
            if self.sod_proj_mode == 'all':
                x_purified[i] = xi_proj
            else:
                x_purified[i, outlier_mask] = xi_proj[outlier_mask]
            
        return x_purified, torch.stack(outlier_masks)


    def forward(self, x: torch.Tensor, return_each=False, return_attn=False):
        B, nc, w, h = x.shape
        x = self.conv1(x)
        feat_w, feat_h = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        if x.shape[1] != self.positional_embedding.shape[0]:
            x = x + self.interpolate_pos_encoding(x, w, h).to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
           
        x = x.permute(1, 0, 2)
        
        # Collect intermediate representations through the network
        hidden_states = []
        attention_weights = []
        accumulated_attn = 0
        
        for idx, blk in enumerate(self.transformer.resblocks[:-1], start=1):
            x, attn_map = blk(x)
            attn_map[:,:,0,1:] *= self.res_cls * self.res_scale
            hidden_states.append(x)
            attention_weights.append(attn_map)
            accumulated_attn += attn_map[:,:,1:,1:]
            
            if idx == len(self.transformer.resblocks) - 1:
                if self.purify:
                    # SOD & SPR (Subspace Orthogonal Detection & Subspace Projection Recovery)
                    # x is [L, B, D], where L = 1 + N_patches
                    cls_token = x[:1, :, :]  # [1, B, D]
                    patch_tokens = x[1:, :, :]  # [N, B, D]
                    
                    # Process [B, N, D]
                    patch_tokens = patch_tokens.permute(1, 0, 2)
                    
                    pm_method = getattr(self, 'pm', 'SOM')
                    if pm_method == 'Subspace':
                        patch_tokens_purified, outlier_mask = self.subspace_od(patch_tokens)
                    elif pm_method == 'MultiHeadSubspace':
                        # Purification happens inside the final block via custom_attn
                        self.mh_sod.energy_thd = self.sod_energy_thd
                        patch_tokens_purified = patch_tokens
                        outlier_mask = None
                    else:
                        patch_tokens_purified, outlier_mask = self.sod_spr(patch_tokens)
                        
                    patch_tokens_purified = patch_tokens_purified.permute(1, 0, 2)
                    
                    # Reconstruct x with purified tokens
                    x = torch.cat([cls_token, patch_tokens_purified], dim=0)
                    
                    # Overwrite the last hidden state with purified features to ensure consistency
                    # (Though hidden_states[-1] isn't strictly used for ref/aux, it's good practice)
                    hidden_states[-1] = x 
                    
                    patch_token = x[1:]
                else:
                    hidden_states.append(x)
                    patch_token = x[1:]
                    outlier_mask = None


        accumulated_attn /= (len(self.transformer.resblocks) - 1)
        accumulated_attn = accumulated_attn.mean(dim=1)
        
        # Compute pre-adjustment similarity matrix
        ref_feat = hidden_states[8][1:, ...].clone()
        ref_feat = ref_feat.permute(1, 2, 0).reshape(B, self.width, feat_w, feat_h)
        # ref_feat = self.mean_interpolation(ref_feat, outlier_index) # Removed as outlier_index is no longer available
        ref_feat = ref_feat.reshape(B, self.width, feat_w * feat_h).permute(2, 0, 1)
        ref_feat = ref_feat / ref_feat.norm(dim=2, keepdim=True)
        pre_sim = torch.matmul(ref_feat.permute(1, 0, 2), ref_feat.permute(1, 2, 0))
        pre_sim[pre_sim < 0.4] = 0.0
        
        patch_token = self.adaptively_aggregate(patch_token, pre_sim)

        # Refine with final transformer block
        for blk in self.transformer.resblocks[-1:]:
            cls_token = x[:1, ...]
            patch_token = self.custom_attn(blk.attn, blk.ln_1(patch_token), pre_sim) + self.res_cls * cls_token 
            
        # Compute post-adjustment similarity matrix
        aux_feat = hidden_states[3][1:, ...].clone()
        aux_feat = aux_feat / aux_feat.norm(dim=2, keepdim=True)
        post_sim = torch.matmul(aux_feat.permute(1, 0, 2), aux_feat.permute(1, 2, 0))
        post_sim[post_sim < 0.4] = 0.0    
        
        patch_token = self.adaptively_aggregate(patch_token, post_sim)
 
        # Aggregate multi-layer features
        fused_repr = torch.sum(torch.stack(hidden_states[self.cross_s:self.cross_e]), dim=0)
        fused_cls = fused_repr[:1, ...]
        fused_patch = fused_repr[1:, ...]
        last_blk = self.transformer.resblocks[-1]
        fused_patch = self.custom_attn(
            last_blk.attn, last_blk.ln_1(fused_patch), pre_sim
        ) + self.res_cls * fused_cls
        fused_patch = self.adaptively_aggregate(fused_patch, post_sim)
        patch_token += fused_patch
        
        # --- Added Post-Merge MH-SOD ---
        pm_method = getattr(self, 'pm', 'SOM')
        if pm_method == 'MultiHeadSubspace':
            # patch_token: [N, B, D]
            N_tokens, B_batch, D_emb = patch_token.shape
            H_heads = self.heads
            Head_dim = D_emb // H_heads
            
            # Reshape to [B, N, H, D_head]
            patch_token_reshaped = patch_token.permute(1, 0, 2).view(B_batch, N_tokens, H_heads, Head_dim)
            
            # Apply MH-SOD
            # Returns [B, N, D]
            patch_token_purified = self.mh_sod(patch_token_reshaped) 
            
            # Reshape back to [N, B, D]
            patch_token = patch_token_purified.permute(1, 0, 2)
        # -------------------------------
        
        x = torch.cat((cls_token, patch_token), dim=0)
        x = x.permute(1, 0, 2)
        patch_token = patch_token.permute(1, 0, 2)
        
        # Prepare output
        if return_each:
            vis_feat = self.ln_post(patch_token) @ self.proj
        else:   
            vis_feat = self.ln_post(x[:, 0, :]) @ self.proj
        if return_attn:
            attention_weights = torch.stack(attention_weights, dim=0)
            return vis_feat, attention_weights
        else:
            return vis_feat
    
    def custom_attn(self, attn_layer, x: torch.Tensor, sim):
        num_heads = attn_layer.num_heads
        _, bsz, embed_dim = x.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5

        q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)

        q_attn = torch.bmm(q, q.transpose(1, 2)) * scale
        k_attn = torch.bmm(k, k.transpose(1, 2)) * scale
        sim = (sim - torch.mean(sim)) * 3.0
        sim[sim < 0.0] = float('-inf')
        sim = sim.repeat(num_heads, 1, 1)
        attn_weights = F.softmax(k_attn, dim=-1) + F.softmax(q_attn, dim=-1) + F.softmax(sim, dim=-1)
        attn_weights /= 3

        attn_output = torch.bmm(attn_weights, v)
        
        pm_method = getattr(self, 'pm', 'SOM')
        if pm_method == 'MultiHeadSubspace':
            # attn_output: [B*H, N, HeadDim]
            N = attn_output.shape[1]
            # Reshape to [B, H, N, HeadDim] -> Permute to [B, N, H, HeadDim]
            attn_output = attn_output.view(bsz, num_heads, N, head_dim).permute(0, 2, 1, 3)
            
            # Apply MultiHeadSubspaceOD
            attn_output = self.mh_sod(attn_output)
            
            # Output: [B, N, H*HeadDim]
            # Permute to [N, B, H*HeadDim]
            attn_output = attn_output.permute(1, 0, 2)
        else:
            attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
            
        attn_output = attn_layer.out_proj(attn_output)

        return attn_output

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.positional_embedding.shape[0] - 1
        if npatch == N and w == h:
            return self.positional_embedding
        class_pos_embed = self.positional_embedding[[0]]
        patch_pos_embed = self.positional_embedding[1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)
    
    def mean_interpolation(self, fmap, keep_pixels):
        # fmap: [B, C, H, W]
        if len(keep_pixels) == 0:
            return fmap
        b, c, h, w = fmap.shape
        dev = fmap.device
        dt = fmap.dtype
        neigh_kernel = torch.ones((c, 1, 3, 3), device=dev, dtype=dt)
        neigh_kernel[:, :, 1, 1] = 0   # 去掉中心

        xy = torch.tensor(keep_pixels, device=dev, dtype=torch.long)
        spatial_mask = torch.ones((1, 1, h, w), device=dev, dtype=dt)
        spatial_mask[:, :, xy[:, 0], xy[:, 1]] = 0
        blocked_fmap = fmap * spatial_mask
        pad_fmap = F.pad(blocked_fmap, (1, 1, 1, 1))
        pad_mask = F.pad(spatial_mask, (1, 1, 1, 1))

        neigh_sum = F.conv2d(pad_fmap, neigh_kernel, groups=c)
        neigh_count = F.conv2d(pad_mask, neigh_kernel[:, :1], groups=1)
        neigh_count_safe = neigh_count.clone()
        neigh_count_safe[neigh_count_safe == 0] = 1
        neigh_mean = neigh_sum / neigh_count_safe
        update_geo = torch.zeros((1, 1, h, w), device=dev, dtype=dt)
        update_geo[:, :, xy[:, 0], xy[:, 1]] = 1
        updated_fmap = fmap * (1 - update_geo) + neigh_mean * update_geo
        return updated_fmap
    
    def adaptively_aggregate(self, feat: torch.Tensor, sim: torch.Tensor):
        sim_normalized = sim / (sim.sum(dim=-1, keepdim=True) + 1e-6)
        feat_output = torch.matmul(sim_normalized, feat.permute(1, 0, 2))
        return feat_output.permute(1, 0, 2)
    
    ### lof_pytorch source code from SC-CLIP (IEEE TIP 2025), under MIT license.
    # https://github.com/SuleBai/SC-CLIP/blob/main/clip/model.py#L208
    def lof_pytorch(self, x, n_neighbors=30, contamination=0.05):
        distances = torch.norm(x[:, None] - x[None, :], dim=2, p=2) ** 2

        knn_distances, knn_indices = torch.topk(distances, k=n_neighbors+1, largest=False)
        knn_distances, knn_indices = knn_distances[:, 1:], knn_indices[:, 1:]

        k_distances = knn_distances[:, -1].unsqueeze(1).expand_as(knn_distances)
        reach_distances = torch.max(knn_distances, k_distances)

        LRD = n_neighbors / torch.nan_to_num(reach_distances.mean(dim=1), nan=1e-6)

        LRD_ratios = LRD[knn_indices] / LRD.unsqueeze(1)
        LOF_scores = LRD_ratios.mean(dim=1)

        threshold = torch.quantile(LOF_scores.to(torch.float32), 1 - contamination)

        outlier_mask = LOF_scores > threshold
        outlier_indices = torch.where(outlier_mask)[0]

        return outlier_indices, LOF_scores

class CLIP(nn.Module):
    def __init__(self,
                 embed_dim: int, # 512
                 # vision
                 image_resolution: int, # 224
                 vision_layers: Union[Tuple[int, int, int, int], int], # 12
                 vision_width: int, # 768
                 vision_patch_size: int, # 16
                 # text
                 context_length: int, # 77
                 vocab_size: int, # 49408
                 transformer_width: int, # 512
                 transformer_heads: int, # 8
                 transformer_layers: int # 12
                 ):
        super().__init__()
        self.context_length = context_length

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim
            )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask()
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image, return_each=False, return_attn=False):
        return self.visual(image.type(self.dtype), return_each=return_each, return_attn=return_attn)
    
    def encode_image_vis(self, image, return_each=True, return_attn=True):
        return self.visual(image.type(self.dtype), return_each=return_each, return_attn=return_attn)

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, return_each_attn_weights=False)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

    def forward(self, image, text):
        image_features, _ = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text

def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)

def build_model(state_dict: dict):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    convert_weights(model)
    model.load_state_dict(state_dict)
    return model.eval()