
import torch
import clip
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys
import glob

# Ensure we import the local clip module
sys.path.append(os.getcwd())
# Ensure we import local prompts
sys.path.append(os.path.join(os.getcwd(), 'prompts'))

from prompts.imagenet_template import openai_imagenet_template

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
clip_path = '/home/gyj/clip_ckpt/ViT-B-16.pt' 
print(f"Loading CLIP from {clip_path}...")
model, preprocess = clip.load(clip_path, device=device, jit=False)

# Set hyperparameters for SOD
model.visual.sod_energy_thd = 0.90
model.visual.sod_k_min = 3
model.visual.sod_outlier_ratio = 0.8 # default
model.visual.purify = False # We manually call sod, so we can disable the built-in call during encode_image for purity

# Load VOC Class names
def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)
    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split(', ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices

class_names, class_indices = get_cls_idx('./configs/cls_voc21.txt')
print(f"Loaded {len(class_names)} VOC class names/phrases.")

# Encode Text Prompts
print("Encoding text prompts...")
query_features = []
with torch.no_grad():
    for qw in class_names:
        query = clip.tokenize([temp(qw) for temp in openai_imagenet_template]).to(device)
        feature = model.encode_text(query)
        feature /= feature.norm(dim=-1, keepdim=True)
        feature = feature.mean(dim=0)
        feature /= feature.norm()
        query_features.append(feature.unsqueeze(0))
query_features = torch.cat(query_features, dim=0)
query_features = query_features.to(device).float()

# Select 10 images
img_dir = '/home/gyj/sfp/dataset/v21/VOCdevkit/VOC2012/JPEGImages'
img_files = glob.glob(os.path.join(img_dir, '*.jpg'))[:10]

# Prepare Plot
fig, axes = plt.subplots(10, 5, figsize=(20, 40))
plt.subplots_adjust(wspace=0.1, hspace=0.2)

rows = ["Original Image", "BD Score Map", "Outlier Mask", "Sim Map (Before)", "Sim Map (After)"]
for ax, col in zip(axes[0], rows):
    ax.set_title(col, fontsize=16)

print("Processing images...")
for i, img_path in enumerate(img_files):
    print(f"[{i+1}/10] {os.path.basename(img_path)}")
    
    # 1. Load Image
    image = Image.open(img_path).convert("RGB")
    orig_w, orig_h = image.size
    
    # Preprocess
    image_input = preprocess(image).unsqueeze(0).to(device)
    
    # 2. Extract Features (Before Projection)
    with torch.no_grad():
        # Force return_each=True to get [B, N, D]
        # We access encode_image which calls visual()
        # Visual returns x (cls+patches)
        # We need patch tokens
        
        # Standard encode_image returns pooled features or map if return_each=True
        # In this modified CLIP, return_each=True returns [B, N, D] (N=196 for ViT-B/16)
        features_all = model.encode_image(image_input, return_each=True) # [1, 196, 512]
        features = features_all # [1, 196, 512]
        
        # Normalize
        features = features / features.norm(dim=-1, keepdim=True)
        
        # 3. Compute Similarity Map (Before)
        # [1, 196, 512] @ [C, 512].T -> [1, 196, C]
        query_features = query_features.to(features.dtype)
        sim_before = features @ query_features.T
        # Get max sim across classes for each patch to show "segmentation confidence"
        # Or better, visualize the map of the *predicted* class for the whole image
        # Let's use max similarity
        sim_map_before, _ = sim_before.max(dim=-1) # [1, 196]
        sim_map_before = sim_map_before.reshape(14, 14).cpu().numpy()
        
        # 4. Run Subspace OD & Projection
        # Use the method directly from model.visual
        # It expects [B, N, d]
        features_purified, outlier_masks = model.visual.subspace_od(features)
        
        # Normalize Projected Features
        features_purified = features_purified / features_purified.norm(dim=-1, keepdim=True)
        
        # 5. Compute Similarity Map (After)
        sim_after = features_purified @ query_features.T
        sim_map_after, _ = sim_after.max(dim=-1) # [1, 196]
        sim_map_after = sim_map_after.reshape(14, 14).cpu().numpy()
        
        # 6. Get BD Scores & Mask for Visualization
        # We can call get_bd_score manually since subspace_od doesn't return scores
        bd_scores = model.visual.get_bd_score(features[0]) # [196]
        mask = outlier_masks[0].cpu().numpy().reshape(14, 14)
        bd_map = bd_scores.cpu().numpy().reshape(14, 14)
        
    # Plotting
    # Col 1: Original Image
    axes[i, 0].imshow(image)
    axes[i, 0].axis('off')
    
    # Col 2: BD Score Map
    im2 = axes[i, 1].imshow(bd_map, cmap='jet')
    axes[i, 1].axis('off')
    # plt.colorbar(im2, ax=axes[i, 1], fraction=0.046, pad=0.04)
    
    # Col 3: Outlier Mask
    axes[i, 2].imshow(mask, cmap='gray')
    axes[i, 2].set_xlabel(f"Outliers: {mask.sum()}")
    axes[i, 2].set_xticks([])
    axes[i, 2].set_yticks([])
    
    # Col 4: Sim Map Before
    im4 = axes[i, 3].imshow(sim_map_before, cmap='viridis')
    axes[i, 3].axis('off')
    
    # Col 5: Sim Map After
    im5 = axes[i, 4].imshow(sim_map_after, cmap='viridis')
    axes[i, 4].axis('off')

plt.tight_layout()
plt.savefig('sod_visualization_10_images.png')
print("Visualization saved to sod_visualization_10_images.png")
