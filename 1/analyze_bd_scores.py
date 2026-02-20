import torch
import clip
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Ensure we import the local clip module
sys.path.append(os.getcwd())

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
# Note: User's config points to a local checkpoint, but clip.load can load it.
clip_path = '/home/gyj/clip_ckpt/ViT-B-16.pt' 
print(f"Loading CLIP from {clip_path}...")
model, preprocess = clip.load(clip_path, device=device, jit=False)

def get_bd_score(x):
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

def otsu_threshold(scores):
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

# Load an image
img_path = '/home/gyj/sfp/dataset/v21/VOCdevkit/VOC2012/JPEGImages/2007_000032.jpg'
if not os.path.exists(img_path):
    # Try another one if not found
    img_path = '/home/gyj/sfp/dataset/v21/VOCdevkit/VOC2012/JPEGImages/2007_000033.jpg'

print(f"Processing image: {img_path}")
image = Image.open(img_path)

# Preprocess
image_input = preprocess(image).unsqueeze(0).to(device)

# Encode
print("Extracting features...")
with torch.no_grad():
    try:
        features = model.encode_image(image_input, return_each=True)
    except TypeError:
        # If standard CLIP doesn't support return_each, we might need to rely on the local clip being loaded correctly.
        # If it fails, we know we didn't load the modified CLIP.
        print("Error: encode_image does not support return_each. Make sure local clip is imported.")
        sys.exit(1)
        
    # features shape: [1, 196, 512] (for ViT-B/16)
    features = features[0] # [196, 512]
    
    # Normalize
    features = features / features.norm(dim=-1, keepdim=True)
    
    # Calculate BD scores
    bd_scores = get_bd_score(features)
    
    # Otsu
    threshold = otsu_threshold(bd_scores)
    
    # Analyze
    inliers = bd_scores <= threshold
    outliers = bd_scores > threshold
    
    print("-" * 30)
    print(f"Total patches: {len(bd_scores)}")
    print(f"Min Score: {bd_scores.min().item():.6f}")
    print(f"Max Score: {bd_scores.max().item():.6f}")
    print(f"Mean Score: {bd_scores.mean().item():.6f}")
    print(f"Otsu Threshold: {threshold.item():.6f}")
    print(f"Number of Inliers (Score <= Thresh): {inliers.sum().item()}")
    print(f"Number of Outliers (Score > Thresh): {outliers.sum().item()}")
    print("-" * 30)
    
    # Print sorted scores to show the gap
    sorted_scores, _ = torch.sort(bd_scores)
    # print("\nSorted Scores:")
    # print(sorted_scores)
    
    # Save scores to file for inspection
    with open("bd_scores_dump.txt", "w") as f:
        for s in sorted_scores:
            f.write(f"{s.item():.6f}\n")
    print("Scores dumped to bd_scores_dump.txt")
    
    # Visualize
    plt.figure(figsize=(10, 6))
    plt.plot(sorted_scores.cpu().numpy(), label='Sorted BD Scores')
    plt.axhline(y=threshold.item(), color='r', linestyle='--', label=f'Otsu Threshold ({threshold.item():.4f})')
    plt.xlabel('Patch Index (Sorted)')
    plt.ylabel('BD Score')
    plt.title('Distribution of BD Scores and Otsu Threshold')
    plt.legend()
    plt.grid(True)
    plt.savefig('bd_score_distribution.png')
    print("Plot saved to bd_score_distribution.png")
