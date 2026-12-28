import sys, torch
from safetensors import safe_open

for path in sys.argv[1:]:
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        norms = []
        for ak in sorted(k for k in keys if "lora_A" in k or "lora_down" in k):
            bk = ak.replace("lora_A", "lora_B").replace("lora_down", "lora_up")
            if bk not in keys:
                continue
            A, B = f.get_tensor(ak).float(), f.get_tensor(bk).float()
            if A.ndim == 2 and B.ndim == 2 and B.shape[1] == A.shape[0]:
                norms.append(torch.clamp(((B.T @ B) * (A @ A.T)).sum(), min=0.0).sqrt().item())
        print(path, f"layers={len(norms)} mean={sum(norms)/len(norms):.4f} max={max(norms):.4f}")