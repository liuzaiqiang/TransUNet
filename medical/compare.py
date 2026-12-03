"""Compose real predictions, checking mask and image identity; no neural inference."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from .data import DATA,h5_read,acdc_state,acdc_cases,NAMES,ACDC_NAMES

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['Synapse','ACDC'],required=True);p.add_argument('--data-root');p.add_argument('--sample',required=True,action='append',help='case_id:slice_index');p.add_argument('--model',required=True,action='append',help='display_name=prediction_directory');p.add_argument('--out',required=True);p.add_argument('--dpi',type=int,default=300);a=p.parse_args()
    import matplotlib;matplotlib.use('Agg')
    from matplotlib import pyplot as plt, colors as mcolors
    root=Path(a.data_root or DATA/a.dataset)
    models=[(m.split('=',1)[0],Path(m.split('=',1)[1])) for m in a.model]
    if len({m[0] for m in models})!=len(models):raise ValueError('Duplicate model name')
    fig,axs=plt.subplots(len(a.sample),len(models)+2,figsize=(2.15*(len(models)+2),2.2*len(a.sample)),squeeze=False)
    names=NAMES if a.dataset=='Synapse' else ACDC_NAMES
    cmap={k:mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in ['red','darkorange','yellow','forestgreen','blue','purple','magenta','cyan'][:len(names)-1]}
    # Reuse EMCAD overlay library rather than inventing a color ordering.
    def draw(ax,x,y=None):
        if y is None:ax.imshow(x,cmap='gray')
        else:
            from segmentation_mask_overlay import overlay_masks
            f=overlay_masks(x,[y==j for j in range(1,len(names))],labels=names[1:],colors=cmap,mask_alpha=.5)
            try:
                f.canvas.draw();im=np.asarray(f.canvas.buffer_rgba()).copy();ax.imshow(im)
            finally:plt.close(f)
        ax.axis('off')
    try:
        for row,s in enumerate(a.sample):
            case,idx=s.rsplit(':',1);idx=int(idx)
            if a.dataset=='Synapse':x,y=h5_read(root/'test_vol_h5'/(case+'.npy.h5'))
            else:
                state,_=acdc_state(root);matches=[(n,p) for n,_,p in state['test'] if n==case]
                if len(matches)!=1:raise ValueError('Unknown ACDC case: '+case)
                from .data import acdc_read
                x,y=acdc_read(matches[0][1],3)
            if not 0<=idx<len(x):raise ValueError('Invalid slice')
            predictions=[]
            for _,d in models:
                f=d/(case+'.npz')
                if f.is_file():
                    with np.load(f,allow_pickle=False) as z:
                        g=z['gt'];pred=z['prediction'];img=z['image'] if 'image' in z else None
                else:
                    import SimpleITK as sitk
                    g=sitk.GetArrayFromImage(sitk.ReadImage(str(d/(case+'_gt.nii.gz'))));pred=sitk.GetArrayFromImage(sitk.ReadImage(str(d/(case+'_pred.nii.gz'))));img=sitk.GetArrayFromImage(sitk.ReadImage(str(d/(case+'_img.nii.gz'))))
                if img is None:raise ValueError(f'Original image evidence missing: {d}; export image with mask before comparison')
                if not np.array_equal(y,g) or not np.allclose(x,img,rtol=1e-6,atol=1e-6) or pred.shape!=y.shape or not np.isin(pred,range(len(names))).all():raise ValueError(f'Image/GT/prediction mismatch: {case} {d}')
                predictions.append(pred[idx])
            x,y=x[idx],y[idx]
            draw(axs[row,0],x)
            for i,pred in enumerate(predictions,1):draw(axs[row,i],x,pred)
            draw(axs[row,-1],x,y)
        for ax,n in zip(axs[0],['Image']+[n for n,_ in models]+['GT']):ax.set_title(n,fontsize=10)
        fig.tight_layout(pad=.3);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(out)
        fig.savefig(out,dpi=a.dpi,bbox_inches='tight')
    finally:plt.close(fig)
if __name__=='__main__':main()
