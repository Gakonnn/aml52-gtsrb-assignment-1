# %%
# md
## B3  /  Training from scratch
This network keeps spatial information through a final 4 by 4 map. A strided 5 by 5 stem and two max pools reduce the resolution. The next 3 by 3 layers have 32, 48, 64 and 96 channels. The last layer can distinguish a left arrow from a right arrow even if the same local features fire. Augmentation uses mild affine transformations and noise. A one-cycle schedule increases the step size early and anneals it near the end.
# %%
# Avoid a native MPS crash on macOS 14 in the local PyTorch build.
if device=='mps' and int(platform.mac_ver()[0].split('.')[0])<15:
    device = 'cpu'
print('Training device',device)

def seed_torch():
    random.seed(s)
    torch.manual_seed(s)
    if device=='cuda':
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def sign_net(width=16):
    def block(ci,co,k=3,stride=1):
        return nn.Sequential(nn.Conv2d(ci,co,k,stride,padding=k//2,bias=False),
                             nn.BatchNorm2d(co),nn.ReLU())
    return nn.Sequential(block(3,width,5,2),block(width,32),nn.MaxPool2d(2),
                         block(32,48),block(48,64),nn.MaxPool2d(2),
                         block(64,96),nn.Flatten(),nn.Linear(96*16,192,bias=False),
                         nn.BatchNorm1d(192),nn.ReLU(),nn.Dropout(.3),nn.Linear(192,K))

def tensor_batch(x):
    t = torch.as_tensor(x,device=device,dtype=torch.float32).permute(0,3,1,2)
    t = t-t.mean((1,2,3),keepdim=True)
    return t*torch.rsqrt(t.square().mean((1,2,3),keepdim=True)+36)

def warp(x,theta):
    grid = F.affine_grid(theta,x.size(),align_corners=False)
    return F.grid_sample(x,grid,mode='bilinear',padding_mode='border',
                         align_corners=False)

def augment_torch(x):
    n = len(x)
    angle,scale,aspect,shear,dx,dy = torch.rand(6,n,device=device)*2-1
    a = angle*.22
    u,v = a.cos()*(1+.15*scale),a.sin()*(1+.15*scale)
    theta = torch.stack([u+.09*aspect,-v+.08*shear,.12*dx,
                         v,u-.09*aspect,.12*dy],1).view(-1,2,3)
    z = warp(x,theta)
    return z+.035*torch.randn_like(z)

@torch.no_grad()
def torch_scores(net,images,tta=False):
    net.eval()
    batches = []
    for j in range(0,len(images),256):
        x = tensor_batch(images[j:j+256])
        z = net(x)
        if tta:
            for scale in (.93,1.07):
                theta = x.new_tensor([[scale,0,0],[0,scale,0]])
                z += net(warp(x,theta.expand(len(x),-1,-1)))
            z /= 3
        batches.append(z.cpu().numpy())
    return np.vstack(batches)
# %%
def fit_torch(fit,valid,epochs,width=16,bs=256,lr=.004):
    seed_torch()
    gen = rng()
    net = sign_net(width).to(device,memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    steps = (len(fit)+bs-1)//bs
    sched = torch.optim.lr_scheduler.OneCycleLR(optim,lr,epochs=epochs,
                                               steps_per_epoch=steps,pct_start=.15)
    best,history = -1.,[]
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        t = time.perf_counter()
        order = gen.permutation(fit)
        stats = torch.zeros(2,device=device)
        for i in range(0,len(order),bs):
            idx = order[i:i+bs]
            x = augment_torch(tensor_batch(X[idx]))
            y = torch.as_tensor(Y[idx],device=device,dtype=torch.long)
            optim.zero_grad(set_to_none=True)
            z = net(x.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(z,y)
            loss.backward()
            optim.step()
            sched.step()
            stats[0] += loss.detach()*len(idx)
            stats[1] += (z.detach().argmax(1)==y).sum()
        ce,acc = (stats.cpu().numpy()/len(order)).tolist()
        if valid is not None:
            z = torch_scores(net,X[valid])
            v = float((z.argmax(1)==Y[valid]).mean())
            vloss = float(softmax_with_cross_entropy(z,Y[valid])[0])
            if v>best:
                best,chosen = v,epoch+1
                saved = {k:p.detach().cpu().clone() for k,p in net.state_dict().items()}
        else:
            v,vloss = None,None
        history.append([ce,acc,vloss,v,time.perf_counter()-t])
        with open('epochs.csv','a',encoding='utf8') as f:
            csv.writer(f).writerow([RUN,len(fit),epoch+1,*history[-1]])
        if epoch==0 or (epoch+1)%5==0 or epoch==epochs-1:
            print(f'{epoch+1:2} train {acc:.3%}  val {v}  {history[-1][-1]:.2f} s')
    if valid is not None:
        net.load_state_dict(saved)
    else:
        chosen,best = epochs,None
    config = dict(width=width,epochs=epochs,bs=bs,lr=lr,optim='AdamW',
                  schedule='OneCycle',device=device,train_size=len(fit),
                  augmentation='affine + noise',weight_decay=.01)
    record('B3 torch',config,best,time.perf_counter()-start,
           selected_epoch=chosen,history=history)
    return net,np.array(history),chosen
# %%
deep,deep_hist,chosen = fit_torch(tr,va,20)
curves(deep_hist,'PyTorch CNN')
print('Selected epoch',chosen)
# %%
# md
### Threshold tuning on held-out tracks
For each class k I subtract tau times log(training frequency) from its logit. A positive tau lowers the effective threshold for rare signs. The validation objective is macro recall, with smaller changes preferred on ties. The unadjusted model uses the same weights, inputs and scale averaging. This isolates the effect of class thresholds. 
# %%
def prior(y):
    counts = np.bincount(y,minlength=K)
    return np.log(counts/counts.sum())

valid_logits = torch_scores(deep,X[va],True)
options = np.arange(0,2.01,.25)
table = []
for tau in options:
    pred = (valid_logits-tau*prior(Y[tr])).argmax(1)
    score = balanced_accuracy_score(Y[va],pred)
    table.append(score)
    print(f'tau {tau:4.2f}  accuracy {(pred==Y[va]).mean():.3%}  macro {score:.3%}')
tau = float(options[1+np.argmax(table[1:])])
print('Best positive adjustment for comparison',tau)
print('Preferred by validation',tau if max(table[1:])>table[0] else 0.)
# %%
# md
### Final fit
Once the architecture and class adjustment are fixed, refit from scratch on all training tracks. The schedule spans the same number of epochs. This recovers the held-out data. The refit has no independent validation score. The final evaluation uses the average of logits at the original scale and two nearby scales.
# %%
final_net,_,_ = fit_torch(np.arange(len(Y)),None,len(deep_hist))
