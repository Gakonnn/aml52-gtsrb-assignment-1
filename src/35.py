# %%
# md
## B4  /  Geometry on two moons
All four MLPs use the same data and observation window. A region is identified by the complete binary activation pattern, including both hidden layers for the deep network. A fixed pattern makes each inequality linear in the original coordinates. Its intersection with the viewing rectangle is convex, so disconnected components do not need separate IDs. A finite grid can miss thin regions.
# %%
from sklearn.model_selection import train_test_split
moon_x, moon_y = make_moons(n_samples=1000,noise=.2,random_state=s)
mt,mv = train_test_split(np.arange(1000),test_size=.2,random_state=s,
                         stratify=moon_y)
gx,gy = np.meshgrid(np.linspace(-2,3,400),np.linspace(-1.5,2,400))
grid = np.c_[gx.ravel(),gy.ravel()]

def regions(net):
    codes = []
    for block in np.array_split(grid,40):
        net(block,False)
        flags = np.hstack([l.on for l in net.layers if isinstance(l,ReLU)])
        codes.append(np.packbits(flags,axis=1))
    codes = np.ascontiguousarray(np.vstack(codes))
    words = codes.view(np.dtype((np.void,codes.shape[1]))).ravel()
    patterns, ids = np.unique(words,return_inverse=True)
    return len(patterns), ids.reshape(gx.shape)

def train_moons(widths):
    sizes, layers, gen = [2,*widths,2], [], rng()
    for n,m in zip(sizes,sizes[1:]):
        layers.extend([FullyConnected(n,m,gen,float),ReLU()])
    net = Net(*layers[:-1])
    opt = Adam(net.params)
    t = time.perf_counter()
    counts = {0:regions(net)[0]}
    for e in range(1,101):
        for idx in np.array_split(gen.permutation(mt),10):
            net.zero()
            loss,grad = softmax_with_cross_entropy(net(moon_x[idx]),moon_y[idx])
            net.backward(grad)
            opt.step(cosine(.01,e-1,100))
        if e in (1,5,20,100):
            counts[e],ids = regions(net)
    acc = (net(moon_x[mv],False).argmax(1)==moon_y[mv]).mean()
    record('B4 moons',dict(widths=widths,epochs=100,lr=.01,optim='Adam',bs=80),
           float(acc),time.perf_counter()-t,regions=counts)
    print('Epoch : region count',counts)
    return net,counts,ids
moons = {str(w):train_moons(w) for w in ([8],[32],[128],[16,16])}
# %%
fig,axes = plt.subplots(2,2,figsize=(9,6.3),layout='constrained')
for ax,(name,(_,counts,ids)) in zip(axes.flat,moons.items()):
    colours = rng().permutation(counts[100])
    ax.imshow(colours[ids],extent=(-2,3,-1.5,2),origin='lower',
              interpolation='nearest',cmap='turbo',alpha=.75,aspect='auto')
    for k,col in enumerate(('black','white')):
        pts = moon_x[moon_y==k]
        ax.scatter(*pts.T,c=col,s=5,edgecolors='#202020',lw=.25,label=f'Class {k}')
    ax.grid(False)
    ax.set(title=f'{name} · {counts[100]} regions',xlabel='x1',ylabel='x2')
    ax.legend(loc='upper right',fontsize=7)
plt.show()
fig,ax = plt.subplots(figsize=(8,3.4),layout='constrained')
for name,(_,counts,_) in moons.items():
    ax.plot(list(counts),list(counts.values()),'o-',label=name)
ax.set(xscale='symlog',yscale='log',title='Activation regions during training',
       xlabel='Epoch (symmetric log)',ylabel='Observed regions (log)')
ax.set_xticks([0,1,5,20,100],labels=['0','1','5','20','100'])
ax.legend(title='Hidden widths',ncol=2)
plt.show()
# %%
def affine_example(net,ids):
    labels = ids.ravel()
    subset = grid[labels==np.bincount(labels).argmax()]
    expected = net(subset,False)
    A,offset = np.eye(2),np.zeros(2)
    for layer in net.layers:
        if isinstance(layer,FullyConnected):
            A = A @ layer.W.value
            offset = offset @ layer.W.value + layer.b.value
        else:
            assert (layer.on==layer.on[0]).all()
            A *= layer.on[0]
            offset *= layer.on[0]
    error = abs(subset @ A+offset-expected).max()
    print('Largest region of [16,16]:',len(subset),'grid points')
    print('Logits = x @ A + offset. A =\n',A,'\noffset =',offset)
    print('Maximum absolute error',error)
    assert error<1e-10
affine_example(moons['[16, 16]'][0],moons['[16, 16]'][2])
for name,(_,v,_) in moons.items():
    print(name, 'initial', v[0], 'peak sampled', max(v.values()),'final', v[100])
# %%
# md
At initialisation every bias is zero, so the first layer's switching lines all meet at the origin. Training offsets these lines and can move their intersections into or out of the window. The loss rewards classification, so a monotone rise in region count is not required.

The widths 8, 32 and 128 control how many lines can intersect. With two layers, the second set of boundaries can bend where the first pattern changes. Compare [32] and [16, 16], which use the same total number of hidden units. Depth permits more complex partitions but does not guarantee that training will use them. A large region count alone says little about classification. Universal approximation concerns the existence of weights for a desired accuracy on a compact set. This experiment illustrates the mechanism, without proving convergence or generalisation.
