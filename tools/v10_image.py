"""V10 supervised CNN with auxiliary targets derived only from training profiles."""
import numpy as np
import torch
from torch import nn
from v10_raw import OUT,rows


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        cin=3
        for cout in (32,48,80,128):
            layers.extend([nn.Conv2d(cin,cout,3,2,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(),
                           nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU()])
            cin=cout
        self.layers=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(cin,10))

    def forward(self,x):
        return self.layers(x)


def pixels(images,indices,device):
    return torch.from_numpy(images[indices]).to(device).permute(0,3,1,2).float()/127.5-1


def train_cnn(df,idx,images,counts,seed):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=ConvNet().to(device,memory_format=torch.channels_last)
    idx=idx[counts[idx]>0]
    starts=counts.cumsum()-counts
    s=df.AdoptionSpeed.to_numpy()
    targets=np.column_stack([s>=3,s[:,None]>np.arange(4),df.Type==2,df.Age<4,df.Quantity>1,
                             df.FurLength>1,df.MaturitySize>2])
    truth=torch.tensor(targets,dtype=torch.float32,device=device)
    weights=torch.tensor([1.,.1,.15,.15,.2,.28,.18,.14,.1,.1],device=device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    epochs=12
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0025,epochs=epochs,steps_per_epoch=(len(idx)+127)//128)
    for epoch in range(epochs):
        order=rng.permutation(idx)
        for start in range(0,len(order),128):
            j=order[start:start+128]
            x=pixels(images,starts[j]+rng.integers(counts[j]),device)
            x=torch.where(torch.rand((len(j),1,1,1),device=device)<.5,x.flip(3),x)
            x=x*(.85+.3*torch.rand((len(j),1,1,1),device=device))
            x=x+.14*torch.rand((len(j),3,1,1),device=device)-.07
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                logits=net(x)
                loss=nn.functional.binary_cross_entropy_with_logits(logits,truth[j],weight=weights)
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.inference_mode()
def aggregate(net,images,counts,idx):
    starts=counts.cumsum()-counts
    owner=np.repeat(np.arange(len(idx)),counts[idx])
    out=np.zeros((len(idx),10))
    if len(owner):
        paths=np.concatenate([np.arange(starts[i],starts[i]+counts[i]) for i in idx])
        for a in range(0,len(paths),128):
            x=pixels(images,paths[a:a+128],next(net.parameters()).device)
            values=(net(x)+net(x.flip(3)))/2
            np.add.at(out,owner[a:a+128],values.cpu().numpy())
    return out/np.maximum(1,counts[idx,None])

def splits(df):
    from sklearn.model_selection import GroupKFold,GroupShuffleSplit
    g=np.load(OUT/'groups.npy') if (OUT/'groups.npy').exists() else df.RescuerID.to_numpy()
    for k,(outer,va) in enumerate(GroupKFold(5).split(df,groups=g)):
        a,b=next(GroupShuffleSplit(1,test_size=.18,random_state=101+k).split(outer,groups=g[outer]))
        tr,cal=outer[a],outer[b]
        assert not set(g[tr])&set(g[cal]) and not set(g[outer])&set(g[va])
        yield k,tr,cal,va


if __name__=='__main__':
    import psutil,subprocess,time,gc
    torch.set_num_threads(3)
    df=rows()
    images=np.load(OUT/'pixels.npy',mmap_mode='r')
    counts=df.PhotoAmt.to_numpy(int)
    with np.load(OUT/'order.npz') as z:
        np.testing.assert_array_equal(z['ids'],df.PetID.to_numpy(str))
        np.testing.assert_array_equal(z['counts'],counts)
    assert len(images)==counts.sum()
    for k,tr,cal,va in splits(df):
        while True:
            free,use=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(','))
            if free>3500 and use<30 and psutil.virtual_memory().available>3*2**30:
                break
            time.sleep(30)
        net=train_cnn(df,tr,images,counts,981+k)
        torch.save(net.cpu().state_dict(),OUT/f'cnn{k}.pt')
        net.cuda()
        idx=np.r_[cal,va]
        z=aggregate(net,images,counts,idx)
        assert np.isfinite(z).all()
        np.savez(OUT/f'cnn{k}.npz',ids=df.PetID.to_numpy(str)[idx],z=z)
        del net
        gc.collect()
        torch.cuda.empty_cache()
        print('Completed fold',k+1,flush=True)
