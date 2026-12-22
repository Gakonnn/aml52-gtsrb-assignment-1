# %%
# md
## B2  /  Colour and local detail
A second NumPy model retains colour and adds a local contrast channel. For each pixel an integral image gives the sum in a 7 by 7 neighbourhood. Subtracting the neighbourhood mean makes digits and edges visible in uneven light. The additional channels, greater width and longer schedule change together, so this comparison cannot isolate the contribution of colour. I select the model using grouped validation only.
# %%
def colour_input(x):
    rgb = x.astype(np.float32)
    gray = rgb.mean(3)
    padded = np.pad(gray,((0,0),(3,3),(3,3)),mode='edge')
    integral = np.pad(padded.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
    local = (integral[:,7:,7:]+integral[:,:-7,:-7]
             -integral[:,7:,:-7]-integral[:,:-7,7:])/49
    detail = standardize((gray-local)[...,None])
    return np.concatenate([standardize(rgb),detail],axis=3)

def colour_cnn():
    gen = rng()
    return Net(Conv2d(4,24,5,gen,2,2),ReLU(),MaxPool2d(),
               Conv2d(24,48,3,gen,1,1),ReLU(),MaxPool2d(),Flatten(),
               FullyConnected(768,160,gen),BatchNorm1d(160),ReLU(),
               Dropout(.2,gen),FullyConnected(160,K,gen))

def colour_predict(net,x):
    return np.vstack([net(colour_input(x[j:j+256]),False)
                      for j in range(0,len(x),256)])

def fit_colour(epochs=24,lr=.003):
    net,gen = colour_cnn(),rng()
    opt = Adam(net.params)
    start = time.perf_counter()
    best,history = -1.,[]
    for e in range(epochs):
        t = time.perf_counter()
        order = gen.permutation(tr)
        loss_sum,count = 0.,0
        for j in range(0,len(order),256):
            idx = order[j:j+256]
            batch = translate(X[idx],gen,2)
            net.zero()
            z = net(colour_input(batch))
            loss,g = softmax_with_cross_entropy(z,Y[idx])
            loss_sum += len(idx)*loss
            count += (z.argmax(1)==Y[idx]).sum()
            for layer in net.layers[:0:-1]:
                g = layer.backward(g)
            net.layers[0].backward(g,need_input=False)
            l2(net.params,1e-5)
            opt.step(cosine(lr,e,epochs))
        z = colour_predict(net,X[va])
        v = (z.argmax(1)==Y[va]).mean()
        ce = softmax_with_cross_entropy(z,Y[va])[0]
        if v>best:
            best,best_epoch = float(v),e+1
            saved = [p.copy() for p in state(net)]
        history.append([loss_sum/len(order),count/len(order),ce,v,time.perf_counter()-t])
        if e==0 or (e+1)%4==0:
            print(f'{e+1:2}  val {v:.2%}  CPU {history[-1][-1]:.2f} s')
    for a0,b0 in zip(state(net),saved):
        a0[...] = b0
    record('B2 colour',dict(epochs=epochs,lr=lr,bs=256,shift=2,optim='Adam',
                             schedule='cosine',l2=1e-5,channels=[4,24,48]),
           best,time.perf_counter()-start,best_epoch=best_epoch,
           history=np.asarray(history).tolist())
    return net,np.array(history)
# %%
colour,colour_hist = fit_colour()
curves(colour_hist,'Colour CNN')
use_colour = colour_hist[:,3].max()>conv_hist[:,3].max()
print('Selected for B2:', 'colour' if use_colour else 'luminance')
print('Slowest colour epoch (s)',colour_hist[:,4].max())
