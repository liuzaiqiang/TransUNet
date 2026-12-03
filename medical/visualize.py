from pathlib import Path
import numpy as np
from PIL import Image
from .data import NAMES,ACDC_NAMES

def save_masks(out,case,x,y,p,kind,overlay=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/(case+'.npz'),image=x.astype(np.float32),prediction=p.astype(np.uint8),gt=y.astype(np.uint8))
    if overlay:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt,colors as mcolors
        from segmentation_mask_overlay import overlay_masks
        names=NAMES if kind=='Synapse' else ACDC_NAMES
        colors=['red','darkorange','yellow','forestgreen','blue','purple','magenta','cyan'][:len(names)-1]
        cmap={k:mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in colors}
        for i in range(len(x)):
            for name,mask in [('gt',y[i]),('pred',p[i])]:
                fig=overlay_masks(x[i],[mask==j for j in range(1,len(names))],labels=names[1:],colors=cmap,mask_alpha=.5)
                try:fig.savefig(out/f'{case}_{i}_{name}.png',bbox_inches='tight',dpi=300)
                finally:plt.close(fig)
            a=np.zeros((*y[i].shape,3),np.uint8);a[(p[i]!=0)&(p[i]!=y[i])]=[255,0,0];a[(y[i]!=0)&(p[i]!=y[i])]=[0,100,255];a[(p[i]!=0)&(y[i]!=0)&(p[i]!=y[i])]=[255,0,255]
            Image.fromarray(a).save(out/f'{case}_{i}_error.png')
