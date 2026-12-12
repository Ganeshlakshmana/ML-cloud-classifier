"""Download pretrained weights NOW, while the internet works. Venue Wi-Fi with 100
people downloading the same 100 MB file is a classic hackathon time sink.

    python download_weights.py
"""
import timm

MODELS = [
    "efficientnet_b0",          # 5M params  - fast first model, great on CPU/MPS
    "convnext_tiny",            # 28M params - usually the most accurate of the three
    "resnet50",                 # 25M params - classic baseline, matches the papers
    "vit_small_patch14_dinov2", # 22M params - DINOv2 features, strong frozen baseline (img-size 224 ok)
]

for name in MODELS:
    try:
        m = timm.create_model(name, pretrained=True, num_classes=0)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"OK   {name:28s} {n:5.1f}M params  (cached)")
    except Exception as e:
        print(f"FAIL {name:28s} {type(e).__name__}: {str(e)[:100]}")
