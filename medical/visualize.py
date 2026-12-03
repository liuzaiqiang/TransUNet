"""Lossless masks plus EMCAD-compatible overlays, independently rerenderable."""
from pathlib import Path
import numpy as np
from PIL import Image
from .data import NAMES,ACDC_NAMES

def check_overlay():
    import matplotlib
    matplotlib.use('Agg')
    from segmentation_mask_overlay import overlay_masks
    return overlay_masks

def render_case(out,case,x,y,p,kind,stride=1,max_slices=0):
    if stride<1 or max_slices<0:raise ValueError('PNG stride must be >=1 and limit >=0')
    overlay_masks=check_overlay()
    from matplotlib import pyplot as plt,colors as mcolors
    names=NAMES if kind=='Synapse' else ACDC_NAMES
    colors=['red','darkorange','yellow','forestgreen','blue','purple','magenta','cyan'][:len(names)-1]
    cmap={k:mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in colors}
    indices=list(range(0,len(x),stride))
    if max_slices and len(indices)>max_slices:
        indices=[indices[j] for j in np.linspace(0,len(indices)-1,max_slices,dtype=int)]
    for i in indices:
        sl=x[i];lo,hi=float(sl.min()),float(sl.max())
        if kind=='Synapse':gray=np.rint(np.clip(sl,0,1)*255).astype(np.uint8)
        else:gray=np.rint(np.clip((sl-lo)/(hi-lo if hi>lo else 1),0,1)*255).astype(np.uint8)
        Image.fromarray(gray).save(out/f'{case}_{i}_image.png')
        Image.fromarray(y[i].astype(np.uint8)).save(out/f'{case}_{i}_gt_mask.png')
        Image.fromarray(p[i].astype(np.uint8)).save(out/f'{case}_{i}_pred_mask.png')
        for name,mask in [('gt',y[i]),('pred',p[i])]:
            fig=overlay_masks(sl,[mask==j for j in range(1,len(names))],labels=names[1:],colors=cmap,mask_alpha=.5)
            try:fig.savefig(out/f'{case}_{i}_{name}.png',bbox_inches='tight',dpi=300)
            finally:plt.close(fig)
        fp=(p[i]!=0)&(p[i]!=y[i]);fn=(y[i]!=0)&(p[i]!=y[i])
        a=np.zeros((*y[i].shape,3),np.uint8);a[fp]=[255,0,0];a[fn]=[0,100,255];a[fp&fn]=[255,0,255]
        Image.fromarray(a).save(out/f'{case}_{i}_error.png')
        Image.fromarray(fp.astype(np.uint8)*255).save(out/f'{case}_{i}_fp.png')
        Image.fromarray(fn.astype(np.uint8)*255).save(out/f'{case}_{i}_fn.png')

def save_masks(out,case,x,y,p,kind,overlay=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/(case+'.npz'),image=x.astype(np.float32),prediction=p.astype(np.uint8),gt=y.astype(np.uint8))
    if overlay:render_case(out,case,x,y,p,kind)

def render_directory(directory,kind,stride=1,max_slices=0):
    check_overlay()
    directory=Path(directory);files=sorted(directory.glob('*.npz'))
    if not files:raise FileNotFoundError(f'No saved predictions: {directory}')
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            x,y,p=z['image'],z['gt'],z['prediction']
        if x.shape!=y.shape or y.shape!=p.shape or x.ndim!=3:raise ValueError(f'Prediction shape mismatch: {f}')
        render_case(directory,f.stem,x,y,p,kind,stride,max_slices)
        print('Rendered',f.stem,flush=True)
