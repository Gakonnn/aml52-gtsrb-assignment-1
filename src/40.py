# %%
# md
## GTSRB  /  Separating physical signs
A track ID is the pair (class folder, filename prefix). Prefixes alone repeat between classes. Within each class I reserve about 15% of tracks and sample exactly as many independent frames for the leakage control. Both experiments use identical optimisation settings and the same number of examples. Only the grouped split guides model selection.
# %%
def load_signs(split):
    ds = torchvision.datasets.GTSRB(root=str(ROOT),split=split,download=True,
                                   transform=torchvision.transforms.Resize((32,32)))
    n = 26640 if split=='train' else 12630
    assert len(ds)==n, (split,len(ds))
    x = np.empty((n,32,32,3),np.uint8)
    y = np.empty(n,np.int64)
    for i,(im,label) in enumerate(ds):
        x[i], y[i] = np.asarray(im),label
    if split=='test':
        return x,y
    keys = [(Path(f).parent.name,Path(f).stem.split('_')[0])
            for f,label in ds._samples]
    lookup = {key:i for i,key in enumerate(sorted(set(keys)))}
    return x,y,np.array([lookup[k] for k in keys])

def partitions(y, tracks):
    group, frame = rng(),rng()
    held, control = [], []
    for k in range(K):
        idx = np.flatnonzero(y==k)
        ids = np.unique(tracks[idx])
        selected = group.permutation(ids)[:max(1,round(.15*len(ids)))]
        v = idx[np.isin(tracks[idx],selected)]
        held.extend(v)
        control.extend(frame.permutation(idx)[:len(v)])
    def split(ids):
        return np.setdiff1d(np.arange(len(y)),ids),np.sort(ids)
    return split(held),split(control)

X,Y,tracks = load_signs('train')
(tr,va),(rt,rv) = partitions(Y,tracks)
assert len(np.unique(tracks))==888
assert not np.intersect1d(tracks[tr],tracks[va]).size
assert np.array_equal(np.bincount(Y[va]),np.bincount(Y[rv]))
print(X.shape,'| tracks',len(np.unique(tracks)),'| fit',len(tr),'| validation',len(va))
for name,fit,valid in [('grouped',tr,va),('random',rt,rv)]:
    print(name,'validation frames from seen tracks',
          f'{np.isin(tracks[valid],tracks[fit]).mean():.2%}')
print('Training counts by class',np.bincount(Y[tr]))
# %%
def standardize(x):
    z = x.astype(np.float32)
    z -= z.mean((1,2,3),keepdims=True)
    return z/np.sqrt((z*z).mean((1,2,3),keepdims=True)+36)

def translate(x, gen, radius):
    delta = gen.integers(-radius,radius+1,(2,len(x),1,1))
    r = np.clip(np.arange(32)[None,:,None]+delta[0],0,31)
    c = np.clip(np.arange(32)[None,None,:]+delta[1],0,31)
    return x[np.arange(len(x))[:,None,None],r,c]

def features(x, cnn, gen=None):
    if gen is not None:
        x = translate(x,gen,2 if cnn else 1)
    if cnn:
        x = x.astype(np.float32) @ np.array([.299,.587,.114],np.float32)
        return standardize(x[...,None])
    return standardize(x).reshape(len(x),-1)

def image_cnn():
    gen = rng()
    return Net(Conv2d(1,16,5,gen,2,2), ReLU(), MaxPool2d(),
               Conv2d(16,32,3,gen,1,1), ReLU(), MaxPool2d(), Flatten(),
               FullyConnected(4*4*32,128,gen), BatchNorm1d(128), ReLU(),
               Dropout(.2,gen), FullyConnected(128,K,gen))
# %%
# md
### Input representation
All source images are resized to RGB 32 by 32. The dense network uses all three channels. The small CNN uses luminance to reduce the first convolution cost. Subtracting the image mean and dividing by a stabilised standard deviation helps with shadows. Random translations repeat border pixels. Reflections could reverse the meaning of a sign and are excluded.
