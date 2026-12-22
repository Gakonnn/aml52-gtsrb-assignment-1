# %%
# md
## B3  /  A second view of the signs
The second classifier preserves full resolution through its first convolution. It uses two convolutions per stage and no strided stem. Its 4th input channel is local contrast. This creates a second source of predictions whose errors may differ from those of the compact RGB model.

The two training runs below can run in a separate process with the same split and seed. A local cache stores only our own trained weights, held-out predictions and run identifier. A fresh directory trains both models from scratch. All reported training runs are logged in experiments.csv.
# %%
def detail_net():
    layers,ci = [],4
    for co in (32,64,128):
        layers += [nn.Conv2d(ci,co,3,padding=1,bias=False),nn.BatchNorm2d(co),
                   nn.ReLU(),nn.Conv2d(co,co,3,padding=1,bias=False),
                   nn.MaxPool2d(2),nn.BatchNorm2d(co),nn.ReLU(),nn.Dropout2d(.08)]
        ci = co
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(2048,256,bias=False),
                         nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.35),nn.Linear(256,K))

def with_detail(t):
    gray = t.mean(1,keepdim=True)
    local = F.avg_pool2d(gray,7,1,3,count_include_pad=False)
    diff = gray-local
    detail = diff*torch.rsqrt(diff.square().mean((2,3),keepdim=True)+.015)
    return torch.cat([t,detail],1).contiguous(memory_format=torch.channels_last)

def resample(t,theta):
    grid = F.affine_grid(theta,t.shape,align_corners=False)
    return F.grid_sample(t,grid.clamp(-31/32,31/32),align_corners=False)

@torch.no_grad()
def detail_scores(net,images,tta=False):
    net.eval()
    result = []
    for j in range(0,len(images),256):
        t = tensor_batch(images[j:j+256])
        z = net(with_detail(t))
        if tta:
            for k in (.94,1.06):
                theta = t.new_tensor([[k,0,0],[0,k,0]]).repeat(len(t),1,1)
                z += net(with_detail(resample(t,theta)))
            z /= 3
        result.append(z.cpu().numpy())
    return np.vstack(result)
# %%
def fit_detail(idx,validation,epochs=28):
    seed_torch()
    gen = rng()
    model = detail_net().to(device,memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,.002,epochs=epochs,steps_per_epoch=(len(idx)+255)//256,pct_start=.18)
    start = time.perf_counter()
    best,hist = -1.,[]
    for e in range(epochs):
        t = time.perf_counter()
        model.train()
        ids = gen.permutation(idx)
        totals = torch.zeros(2,device=device)
        for i in range(0,len(ids),256):
            select = ids[i:i+256]
            x = tensor_batch(X[select])
            y = torch.as_tensor(Y[select],device=device)
            a,r,u,v,dx,dy = torch.rand(6,len(x),device=device)*2-1
            cs = (.21*a).cos()*(1+.14*r)
            sn = (.21*a).sin()*(1+.14*r)
            theta = torch.stack([cs+.08*u,-sn+.07*v,.13*dx,
                                 sn,cs-.08*u,.13*dy],1).reshape(-1,2,3)
            tform = resample(x,theta)+.03*torch.randn_like(x)
            opt.zero_grad(set_to_none=True)
            z = model(with_detail(tform))
            loss = F.cross_entropy(z,y)
            loss.backward()
            opt.step()
            sched.step()
            totals[0] += loss.detach()*len(y)
            totals[1] += (z.detach().argmax(1)==y).sum()
        ce,train = (totals.cpu().numpy()/len(idx)).tolist()
        if validation:
            z = detail_scores(model,X[va])
            acc = float((z.argmax(1)==Y[va]).mean())
            if acc>best:
                best,selected = acc,e+1
                saved = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            acc = None
        hist.append([ce,train,acc,time.perf_counter()-t])
        print(f'Detail {e+1:2}  train {train:.3%}  val {acc}  {hist[-1][-1]:.2f} s')
    if validation:
        model.load_state_dict(saved)
    else:
        best,selected = None,epochs
    record('B3 detail',dict(epochs=epochs,bs=256,lr=.002,weight_decay=.02,
           optim='AdamW',device=device,train_size=len(idx),schedule='OneCycle',
           torch=str(torch.__version__),augmentation='affine + noise'),
           best,time.perf_counter()-start,history=hist,selected_epoch=selected)
    return model

def train_pair(path):
    val_model = fit_detail(tr,True)
    validation = detail_scores(val_model,X[va],True)
    full = fit_detail(np.arange(len(Y)),False)
    weights = {k:v.cpu().numpy() for k,v in full.state_dict().items()}
    np.savez(path,run=RUN,validation=validation,indices=va,**weights)
# %%
cache = ROOT/f'detail_{s}_28.npz'
if not cache.exists():
    train_pair(cache)
detail = detail_net()
with np.load(cache,allow_pickle=False) as data:
    assert np.array_equal(data['indices'],va)
    second_run = str(data['run'])
    detail_val = data['validation']
    detail.load_state_dict({k:torch.tensor(data[k]) for k in detail.state_dict()})
detail = detail.to(device)
print('Detail training run',second_run)
print('Detail grouped accuracy with scale averaging',
      f'{(detail_val.argmax(1)==Y[va]).mean():.3%}')
