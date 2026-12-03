"""Project-relative shared resources; no dependency on the caller's cwd."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.joinpath('..', '..', '..', '..').resolve()
DATA = SHARED / 'data'
PRETRAIN = SHARED / 'pretrained_pth'
SYNAPSE_SPLIT = SHARED / 'benchmark_splits' / 'synapse_fixed.json'
VIT_PRETRAIN_DIR = PRETRAIN / 'vit_checkpoint' / 'imagenet21k'
DEFAULT_PRETRAIN = VIT_PRETRAIN_DIR / 'R50+ViT-B_16.npz'
LEGACY_SNAPSHOT_ROOT = ROOT / 'model_pth' / 'legacy'
