
import os
import json
import re
import glob
from datetime import datetime

# Set the start time to filter logs (approx time when grid search started)
# Assuming 2026-02-18 19:30:00 as a safe start time based on conversation context
start_time_str = "20260218_193000"
start_time = datetime.strptime(start_time_str, "%Y%m%d_%H%M%S")

log_root = "/home/gyj/sfp/work_logs"
results = []

# Regex patterns for config
patterns = {
    "proj_mode": re.compile(r"sod_proj_mode='([^']+)'"),
    "pamr_steps": re.compile(r"pamr_steps=(\d+)"),
    "alpha": re.compile(r"alpha=([\d\.]+)"),
    "lambda": re.compile(r"bla_lambda=([\d\.]+)")
}

# Traverse directories
for root, dirs, files in os.walk(log_root):
    for file in files:
        if file.endswith(".json"):
            # Check timestamp from directory name
            try:
                timestamp_str = os.path.basename(root)
                log_time = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                if log_time < start_time:
                    continue
            except ValueError:
                continue

            json_path = os.path.join(root, file)
            log_path = os.path.join(root, file.replace(".json", ".log"))
            
            # Read mIoU from JSON
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    miou = data.get("mIoU", 0.0)
            except:
                miou = 0.0
            
            # Read Config from Log
            config = {"proj_mode": "N/A", "pamr_steps": "N/A", "alpha": "N/A", "lambda": "N/A"}
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    content = f.read()
                    
                    # Extract values using regex
                    # Note: Config dump format in log might vary, let's try to match the dict structure printed
                    # model = dict(..., sod_proj_mode='all', ...)
                    
                    m_proj = patterns["proj_mode"].search(content)
                    if m_proj: config["proj_mode"] = m_proj.group(1)
                    
                    m_pamr = patterns["pamr_steps"].search(content)
                    if m_pamr: config["pamr_steps"] = m_pamr.group(1)
                    
                    m_alpha = patterns["alpha"].search(content)
                    if m_alpha: config["alpha"] = m_alpha.group(1)
                    
                    m_lambda = patterns["lambda"].search(content)
                    if m_lambda: config["lambda"] = m_lambda.group(1)

            results.append({
                "timestamp": timestamp_str,
                "proj_mode": config["proj_mode"],
                "pamr_steps": config["pamr_steps"],
                "alpha": config["alpha"],
                "lambda": config["lambda"],
                "mIoU": miou
            })

# Sort by mIoU descending
results.sort(key=lambda x: x["mIoU"], reverse=True)

# Print Markdown Table
print("| Rank | Proj Mode | PAMR Steps | Alpha | Lambda | mIoU (%) | Timestamp |")
print("|---|---|---|---|---|---|---|")
for i, r in enumerate(results):
    print(f"| {i+1} | {r['proj_mode']} | {r['pamr_steps']} | {r['alpha']} | {r['lambda']} | **{r['mIoU']:.2f}** | {r['timestamp']} |")

# Also print top 5 concise summary
print("\nTop 5 Configurations:")
for i in range(min(5, len(results))):
    r = results[i]
    print(f"{i+1}. mIoU: {r['mIoU']:.2f}% (Proj={r['proj_mode']}, PAMR={r['pamr_steps']}, A={r['alpha']}, L={r['lambda']})")
