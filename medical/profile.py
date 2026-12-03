import argparse, torch
from .model import build

def main():
    from thop import profile
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['Synapse','ACDC'],required=True);p.add_argument('--size',type=int,default=224);p.add_argument('--device',default='cuda');a=p.parse_args()
    m=build(dict(size=a.size,classes=9 if a.dataset=='Synapse' else 4)).to(a.device).eval();x=torch.randn(1,3,a.size,a.size,device=a.device)
    with torch.no_grad():macs,params=profile(m,inputs=(x,))
    print(dict(input_shape=list(x.shape),thop_reported_MACs=macs,thop_params=params,total_params=sum(p.numel() for p in m.parameters()),note='EMCAD 3-channel input / THOP convention; attention matmul and custom standardized convolutions may be missing; no factor 2'))
if __name__=='__main__':main()
