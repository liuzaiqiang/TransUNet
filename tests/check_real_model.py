"""Execute only in installed target repository. Full original architecture, random-init or actual NPZ."""
import argparse, tempfile, torch
from medical.model import build,load_pretrained,loss_parts
from medical.paths import DEFAULT_PRETRAIN

def main():
    p=argparse.ArgumentParser();p.add_argument('--classes',type=int,choices=[4,9],default=9);p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=1);g=p.add_mutually_exclusive_group();g.add_argument('--pretrained',default=str(DEFAULT_PRETRAIN));g.add_argument('--random-init',action='store_true');a=p.parse_args();d=torch.device(a.device)
    c=dict(size=224,classes=a.classes);m=build(c);print('params',sum(p.numel() for p in m.parameters()))
    if not a.random_init: print('pretrain',load_pretrained(m,a.pretrained)['loaded_fraction'])
    else: print('RANDOM_INIT: architecture check only')
    m=m.to(d);m.train();x=torch.rand(a.batch,1,224,224,device=d);y=torch.randint(0,a.classes,(a.batch,224,224),device=d);opt=torch.optim.SGD(m.parameters(),lr=.001,momentum=.9);seen=[]
    handles=[getattr(m,n).register_forward_hook(lambda mod,inp,out,n=n:seen.append(n)) for n in ('transformer','decoder','segmentation_head')]
    if d.type=='cuda':torch.cuda.reset_peak_memory_stats(d)
    try:
        z=m(x);assert z.shape==(a.batch,a.classes,224,224);assert torch.isfinite(z).all();assert set(seen)=={'transformer','decoder','segmentation_head'};loss,*_=loss_parts(z,y,a.classes);loss.backward();head=m.segmentation_head[0].weight;old=head.detach().clone();assert head.grad is not None and torch.isfinite(head.grad).all();opt.step();assert not torch.equal(old,head)
        print('FORWARD/BACKWARD/UPDATE PASS',float(loss),'peak_allocated',torch.cuda.max_memory_allocated(d) if d.type=='cuda' else None)
        m.eval();
        with torch.no_grad():before=m(x[:1]).cpu()
        with tempfile.TemporaryDirectory() as t:
            path=t+'/m.pth';torch.save(m.state_dict(),path);del m,opt,z,loss,head,old
            m=build(c);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True);m=m.to(d).eval()
            with torch.no_grad():after=m(x[:1]).cpu()
            torch.testing.assert_close(before,after,rtol=1e-4,atol=1e-5)
        print('STRICT RELOAD PASS')
    finally:
        for h in handles:h.remove()
if __name__=='__main__':main()
