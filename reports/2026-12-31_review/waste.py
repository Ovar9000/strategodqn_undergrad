import sys,time,torch; sys.path.insert(0,'.')
from vec.engine import VecStratego
from vec.net import PolicyValueNet, masked_logits, save
d=torch.device('cuda'); CL=torch.channels_last
ck=torch.load('../runs/damped_1/state.pt',map_location=d,weights_only=False)
net=PolicyValueNet(**ck['config']).to(d).to(memory_format=CL); net.load_state_dict(ck['ema']); net.eval()
save(net,'../runs/damped_1/ema_574.pt',iteration=ck['iteration']); pool=ck['pool'].to(d).long(); torch.save(pool.to(torch.uint8).cpu(),'../runs/damped_1/setups_574.pt')
torch.manual_seed(4411); N=1536; e=VecStratego(N,d); i=torch.arange(N,device=d); r=lambda:pool[torch.randint(0,pool.size(0),(N,),device=d)]; e.reset(i,r(),r())
V,A,nb,legal,tail=[],[],[],[],[]
with torch.no_grad():
    while not bool(e.done.all()):
        o,_=e.observe(); 
        with torch.autocast('cuda',dtype=torch.bfloat16): lg,v=net(o.contiguous(memory_format=CL))
        L=e.legal|~e.legal.any(1,keepdim=True); p=torch.softmax(masked_logits(lg,L),1); live=~e.done
        V.append(torch.where(live,v.float()*e.side,torch.full_like(v.float(),float('nan')))); A.append(live); nb.append(e.nb.clone())
        n=L.sum(1); legal.append(torch.where(live,n,0)); tail.append(torch.where(live&(n>64),1-p.topk(64,1).values.sum(1),0.))
        e.step(torch.multinomial(p,1).squeeze(1))
V,A,nb,legal,tail=map(torch.stack,(V,A,nb,legal,tail)); T=V.size(0); tot=float(A.sum()); w=e.winner.float()
print('games',N,'mean plies %.0f'%(tot/N),'draws %.3f'%float((w==0).float().mean()),'ends',torch.bincount(e.end_type,minlength=5).tolist())
print('share of decisions with >64 legal moves %.4f, mean tail mass there %.2e'%(float((legal>64).sum())/tot,float(tail[legal>64].mean())))
for lim in (50,75,100,150): print('nb>=%d: share of plies %.3f, share of games ever there %.3f'%(lim,float(((nb>=lim)&A).sum())/tot,float(((nb>=lim)&A).any(0).float().mean())))
for th in (.9,.95,.97,.98,.99):
  for k in (8,20):
    s=torch.where(V>th,1.,torch.where(V<-th,-1.,0.)); run=torch.zeros(N,device=d); prev=torch.zeros(N,device=d); at=torch.full((N,),T,device=d); who=torch.zeros(N,device=d)
    for t in range(T):
        run=torch.where((s[t]!=0)&(s[t]==prev),run+1,(s[t]!=0).float()); prev=s[t]; hit=(run>=k)&(at==T)&A[t]; at=torch.where(hit,t,at); who=torch.where(hit,s[t],who)
    h=at<T; saved=float((A.sum(0)-at)[h].sum())/tot
    print('|V|>%.2f for %d plies: games %.2f, plies saved %.3f, winner right %.4f'%(th,k,float(h.float().mean()),saved,float((w[h]==who[h]).float().mean())))
