"""Use the target repository's original R50-ViT-B/16; never substitute a different model."""
import copy, hashlib, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def build(c):
    from networks.vit_seg_modeling import VisionTransformer, CONFIGS
    if c['size']%16 or c['size']<32: raise ValueError('Input must be divisible by 16 and >=32')
    cfg=copy.deepcopy(CONFIGS['R50-ViT-B_16'])
    cfg.n_classes=c['classes']; cfg.n_skip=3
    cfg.patches.grid=(c['size']//16,)*2
    return VisionTransformer(cfg,img_size=c['size'],num_classes=c['classes'])

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_pretrained(m,path):
    # Original Google/JAX NPZ conversion, including position embedding resize.
    # A successful complete load_from touches the expected encoder tensors; no strict=False.
    # Track version changes during in-place copies, not value differences (e.g. zero biases).
    p=Path(path); before={n:v._version for n,v in m.named_parameters()}
    with np.load(p,allow_pickle=False) as z:
        keys=sorted(z.files)
        # Original loader uses slash-separated keys; on Linux pjoin is correct.
        m.load_from(z)
    after=dict(m.named_parameters()); loaded=[n for n,v in after.items() if v._version!=before[n]]
    expected=[n for n in after if n.startswith('transformer.')]
    missing=sorted(set(expected)-set(loaded)); unexpected=sorted(set(loaded)-set(expected))
    if missing or unexpected: raise RuntimeError(f'Pretrain load coverage failed: missing={missing}; unexpected={unexpected}')
    if any(not torch.isfinite(v).all().item() for n,v in after.items() if n in loaded): raise RuntimeError('Nonfinite pretrained parameters')
    total=sum(v.numel() for v in after.values()); count=sum(after[n].numel() for n in loaded)
    return dict(path=str(p.resolve()),sha256=sha_file(p),source_keys=keys,loaded=loaded,missing_expected=missing,unexpected_loaded=unexpected,random_init=sorted(set(after)-set(loaded)),loaded_numel=count,total_numel=total,loaded_fraction=count/total)

def loss_parts(z,y,k):
    # Algebraically equivalent to original utils.DiceLoss: squared denominator,
    # all classes including background, batch/spatial sums and smooth 1e-5.
    p=z.float().softmax(1); t=F.one_hot(y,k).permute(0,3,1,2).float(); axes=(0,2,3)
    dice=1-((2*(p*t).sum(axes)+1e-5)/(p.square().sum(axes)+t.square().sum(axes)+1e-5)).mean()
    ce=F.cross_entropy(z.float(),y);return .5*ce+.5*dice,ce,dice
