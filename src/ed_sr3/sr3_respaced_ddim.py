"""Deterministic DDIM respacing of the original SR3 noise schedule.
Reference: Song et al., https://arxiv.org/abs/2010.02502.
"""
import torch


def indices(total, count):
    if not 2 <= count <= total:
        raise ValueError("DDIM steps must be in [2, original schedule length]")
    return [round((total-1)*i/(count-1)) for i in range(count-1,-1,-1)]

@torch.no_grad()
def sample(model, condition, count, eta=0.0, anchor_alpha=None, *, amp=False):
    if not 0 <= eta <= 1:
        raise ValueError("eta must be in [0, 1]")
    grid=indices(model.num_timesteps,count)
    x=torch.randn(condition.shape,device=condition.device,dtype=condition.dtype)
    snapshots=[condition]
    alphas=model.alphas_cumprod
    if anchor_alpha is not None:
        if not 0 < anchor_alpha < 1:
            raise ValueError("anchor alpha must be in (0, 1)")
        start=int((alphas-anchor_alpha).abs().argmin().item())
        grid=indices(start+1,count)
        a=alphas[start]
        x=a.sqrt()*condition+(1-a).sqrt()*x
    for j,t in enumerate(grid):
        a=alphas[t]
        p=alphas[grid[j+1]] if j+1<len(grid) else torch.ones_like(a)
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
            eps=model.denoise_fn(torch.cat((condition,x),dim=1),a.sqrt().expand(x.shape[0],1))
        eps = eps.to(dtype=x.dtype)
        x0=((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
        eps=(x-a.sqrt()*x0)/(1-a).sqrt()
        variance=((1-p)/(1-a)*(1-a/p)).clamp_min(0)
        sigma=eta*variance.sqrt()
        x=p.sqrt()*x0+(1-p-sigma.square()).clamp_min(0).sqrt()*eps
        if eta and j+1<len(grid):
            x=x+sigma*torch.randn_like(x)
        if j % max(1,count//10)==0 or j==len(grid)-1:
            snapshots.append(x)
    return torch.cat(snapshots,dim=0)

if __name__=='__main__':
    assert indices(2000,100)[0]==1999 and indices(2000,100)[-1]==0
    assert len(set(indices(2000,250)))==250
    class Fake:
        num_timesteps=8
        alphas_cumprod=torch.linspace(0.99,0.01,8)
        def denoise_fn(self,x,a):
            assert a.shape==(1,1)
            return torch.zeros_like(x[:,3:])
    torch.manual_seed(7)
    a=sample(Fake(),torch.zeros(1,3,4,4),4)
    torch.manual_seed(7)
    b=sample(Fake(),torch.zeros(1,3,4,4),4)
    assert a.shape==(5,3,4,4) and torch.equal(a,b)
    assert torch.isfinite(a).all() and a[-1].abs().max()<=1
    torch.manual_seed(7)
    c=sample(Fake(),torch.zeros(1,3,4,4),4,eta=1.0)
    assert torch.isfinite(c).all() and not torch.equal(a,c)
    a_t,a_prev=torch.tensor(0.52),torch.tensor(0.6)
    posterior=(1-a_prev)/(1-a_t)*(1-a_t/a_prev)
    assert torch.allclose(posterior,torch.tensor(1/9),atol=1e-6)
    torch.manual_seed(7)
    d=sample(Fake(),torch.ones(1,3,4,4),4,eta=1.0,anchor_alpha=0.25)
    assert torch.isfinite(d).all() and not torch.equal(c,d)
    print('Stochastic respacing and anchor tests passed')
