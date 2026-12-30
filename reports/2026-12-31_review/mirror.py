import sys,time,torch,json
sys.path.insert(0,'.')
from vec.engine import VecStratego, encode
from vec.net import load, NetPolicy, masked_logits
from vec.ladder import play_match_balanced
from vec.setups import diverse_setup_bank
from vec.verify import score_stats
d=torch.device('cuda'); CL=torch.channels_last
perm=torch.arange(59); perm[[34,35,38,39]]=torch.tensor([35,34,39,38]); perm=perm.to(d)
sq=torch.arange(100).view(10,10).flip(1).reshape(-1)
a=torch.arange(3600); s,r=a//36,a%36; dr,k=r//9,r%9
md=torch.tensor([0,1,3,2])[dr]; amap=(sq[s]*36+md*9+k).to(d); sqd=sq.to(d)
flip=lambda o:o[:,perm].flip(3)
def check():
    # mirrored game state must encode to the mirrored observation, with mirrored legal moves
    b=diverse_setup_bank(256,seed=3).to(d); e=VecStratego(256,d); i=torch.arange(256,device=d); e.reset(i,b,b.roll(1,0))
    for _ in range(120):
        e.step(e.legal.float().add(1e-9).multinomial(1).squeeze(1))
    g=lambda x:x[:,sqd]; last=torch.where(e.last<100,sqd[e.last.clamp(max=99)],e.last)
    o,_=e.observe(); o2,_=encode(g(e.own),g(e.opp),g(e.own_rev),g(e.opp_rev),g(e.opp_mov),g(e.opp_long),e.nb,e.ply,e.no_battle_plies,e.max_plies,e.t,own_mov=g(e.own_mov),own_long=g(e.own_long),last=last)
    assert torch.allclose(flip(o),o2,atol=1e-5)
    l1=e._legal_mask(e.own,e.opp); l2=e._legal_mask(g(e.own),g(e.opp)); assert torch.equal(l1[:,amap],l2)
    print('mirror check ok')
class Sym:
    def __init__(s,net,temp): s.net,s.temperature,s.name=net,temp,'sym'
    @torch.no_grad()
    def act(s,env,idx=None):
        o,_=env.observe(idx); L=env.legal if idx is None else env.legal[idx]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            l1,_=s.net(o.contiguous(memory_format=CL)); l2,_=s.net(flip(o).contiguous(memory_format=CL))
        lp=.5*(torch.log_softmax(masked_logits(l1,L),1)+torch.log_softmax(masked_logits(l2[:,amap],L),1))
        lp=torch.where(L,lp,torch.full_like(lp,float('-inf')))
        return lp.argmax(1) if s.temperature==0 else torch.multinomial(torch.softmax(lp/s.temperature,1),1).squeeze(1)
check()
net=load('../runs/damped_1/net_459.pt',d).eval()
# how asymmetric is the network?
e=VecStratego(2048,d); b=diverse_setup_bank(8000,seed=77).to(d); i=torch.arange(2048,device=d); e.reset(i,b[:2048],b[2048:4096]); p=NetPolicy(net,1.0)
for _ in range(100): e.step(p.act(e))
j=(~e.done).nonzero().flatten(); o,_=e.observe(j); L=e.legal[j]
with torch.no_grad():
    l1,v1=net(o.contiguous(memory_format=CL)); l2,v2=net(flip(o).contiguous(memory_format=CL))
p1=torch.softmax(masked_logits(l1,L),1); p2=torch.softmax(masked_logits(l2[:,amap],L),1)
print('ply 100: TV(policy, mirrored) %.3f, |dV| %.3f, same top move %.2f'%(float((p1-p2).abs().sum(1).mean()/2),float((v1-v2).abs().mean()),float((p1.argmax(1)==p2.argmax(1)).float().mean())))
for temp in (1.0,0.0):
  for seed in (int(x) for x in sys.argv[1:]):
    torch.manual_seed(seed); b=diverse_setup_bank(20000,seed=seed).to(d); t=time.time()
    r=play_match_balanced(Sym(net,temp),NetPolicy(net,temp),2000,b,d); s=score_stats(r['wins'],r['losses'],r['draws'])
    print('T',temp,'seed',seed,r['wins'],r['losses'],r['draws'],'%.1f%% +-%.1f z %.2f %.0fs'%(100*s['score'],196*s['se'],s['z'],time.time()-t),flush=True)
