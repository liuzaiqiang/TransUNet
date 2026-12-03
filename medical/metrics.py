import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

def metric(pred,gt,surface=True,spacing=None):
    p,g=np.asarray(pred,bool),np.asarray(gt,bool)
    if p.shape!=g.shape: raise ValueError('Mask shape mismatch')
    tp=int(np.count_nonzero(p&g)); fp=int(np.count_nonzero(p&~g)); fn=int(np.count_nonzero(~p&g)); tn=p.size-tp-fp-fn
    both_empty=not(p.any() or g.any()); one_empty=bool(p.any())!=bool(g.any())
    div=lambda a,b: a/b if b else None
    result=dict(dice=div(2*tp,2*tp+fp+fn),iou=div(tp,tp+fp+fn),precision=div(tp,tp+fp),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),mae=(fp+fn)/p.size,tp=tp,fp=fp,fn=fn,tn=tn,empty='both' if both_empty else 'one' if one_empty else 'none',hd95=None,assd=None)
    if surface and not both_empty and not one_empty:
        st=generate_binary_structure(p.ndim,1); ps=p^binary_erosion(p,structure=st,border_value=0); gs=g^binary_erosion(g,structure=st,border_value=0)
        a=distance_transform_edt(~gs,sampling=spacing)[ps]; b=distance_transform_edt(~ps,sampling=spacing)[gs]
        result['hd95']=float(np.percentile(np.concatenate([a,b]),95)); result['assd']=float((a.mean()+b.mean())/2)
    return result

def summary(rows):
    out={}
    for k in ['dice','iou','hd95','assd','precision','recall','specificity','mae']:
        v=[r[k] for r in rows if r[k] is not None];out[k]=float(np.mean(v)) if v else None;out[k+'_n']=len(v);out[k+'_std']=float(np.std(v)) if v else None
    out['empty_both']=sum(r['empty']=='both' for r in rows);out['empty_one']=sum(r['empty']=='one' for r in rows);out['n']=len(rows)
    return out
