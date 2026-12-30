import sys,torch; sys.path.insert(0,'.')
from vec.search import sample_worlds
from vec.engine import *
from vec.damped import StateBuffer, value_loss
torch.manual_seed(0)
# sampler: 40 hidden, 15 moved, one unmoved square with logit +4 for Marshal
opp=torch.zeros(1,100,dtype=torch.long); r=[k for k,c in enumerate(INITIAL_COUNTS) for _ in range(c)]
opp[0,:40]=torch.tensor(r); no=torch.zeros(1,100,dtype=torch.bool); mov=no.clone(); mov[0,10:25]=True
b=torch.zeros(1,12,100); b[0,10,39]=4.0
for s in (0,60,200,1000,4000): print('swaps',s,'P(Marshal on preferred)',float((sample_worlds(b,opp,no,mov,no,4000,s)[0,:,39]==11).float().mean()))
# marginals
opp=torch.zeros(1,100,dtype=torch.long); opp[0,0],opp[0,1]=FLAG,BOMB
b=torch.full((1,12,100),-20.); b[0,FLAG-1,0]=b[0,BOMB-1,1]=torch.tensor(.8).log(); b[0,BOMB-1,0]=b[0,FLAG-1,1]=torch.tensor(.2).log()
print('two squares, calibrated .8 ->',float((sample_worlds(b,opp,no,no,no,8000,60)[0,:,0]==FLAG).float().mean()))
v=torch.zeros(20); print('value_loss, mse .25, share .25 ->',float(value_loss(v,v+.5,16,.25)))
env=VecStratego(1,'cpu'); buf=StateBuffer(1,1,env); L=torch.zeros(1,3600,dtype=torch.bool); L[0,:94]=True
lp=torch.where(L,-torch.tensor(94.).log(),torch.tensor(float('-inf'))); t=lp.topk(64,1); buf.old_idx[0],buf.old_lp[0]=t.indices.to(torch.int16),t.values.clamp_min(-65000).half()
o=buf.old_log_probs(torch.tensor([0]),L); print('kl_old of identical uniform policies, 94 moves:',float((lp[L].exp()*(lp[L]-o[L])).sum()))
