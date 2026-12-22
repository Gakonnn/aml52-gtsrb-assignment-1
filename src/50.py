# %%
# md
## B1 and B2  /  Optimisation experiments
A memorisation test strips away augmentation, dropout and the need to generalise. Failure on a single batch would point to a broken update, label mapping or gradient. Training-mode accuracy is measured again after each update, using that batch's normalisation statistics.
# %%
def memorise():
    model = mlp(p=0)
    idx = rng().choice(tr,32,replace=False)
    xb, yb = features(X[idx],False), Y[idx]
    opt = Adam(model.params)
    start = time.perf_counter()
    for e in range(1,21):
        model.zero()
        loss,g = softmax_with_cross_entropy(model(xb),yb)
        model.backward(g)
        opt.step(.004)
        acc = (model(xb).argmax(1)==yb).mean()
        print(f'epoch {e:2}  pre-update CE {loss:.4f}  post-update train {acc:.2%}')
        if acc==1:
            break
    record('B1 memorisation',dict(n=32,epochs=e,lr=.004,dropout=0,optim='Adam'),
           None,time.perf_counter()-start,train=float(acc))
    assert acc==1
memorise()
# %%
def state(model):
    buffers = [a for layer in model.layers if isinstance(layer,BatchNorm1d)
               for a in (layer.mean,layer.var)]
    return [p.value for p in model.params]+buffers

def predict_np(model,x,cnn):
    return np.vstack([model(features(x[i:i+256],cnn),False)
                      for i in range(0,len(x),256)])

def fit_np(name,fit,valid,epochs,lr,cnn=False,augment=True,bs=256):
    gen, model = rng(), image_cnn() if cnn else mlp()
    opt = Adam(model.params)
    history, best = [], -1.
    start = time.perf_counter()
    for epoch in range(epochs):
        t = time.perf_counter()
        order = gen.permutation(fit)
        ce, correct = 0.,0
        for i in range(0,len(order),bs):
            idx = order[i:i+bs]
            xb = features(X[idx],cnn,gen if augment else None)
            model.zero()
            z = model(xb)
            loss,g = softmax_with_cross_entropy(z,Y[idx])
            ce += len(idx)*loss
            correct += (z.argmax(1)==Y[idx]).sum()
            if cnn:
                for layer in model.layers[:0:-1]:
                    g = layer.backward(g)
                model.layers[0].backward(g,need_input=False)
            else:
                model.backward(g)
            l2(model.params,1e-5)
            opt.step(cosine(lr,epoch,epochs))
        scores = predict_np(model,X[valid],cnn)
        val_loss = softmax_with_cross_entropy(scores,Y[valid])[0]
        acc = (scores.argmax(1)==Y[valid]).mean()
        if acc>best:
            best, best_epoch = float(acc), epoch+1
            saved = [p.copy() for p in state(model)]
        elapsed = time.perf_counter()-t
        history.append([ce/len(order),correct/len(order),val_loss,acc,elapsed])
        if epoch==0 or (epoch+1)%5==0 or epoch==epochs-1:
            print(f'{name:12} {epoch+1:2}  CE {ce/len(order):.3f}  '
                  f'train {correct/len(order):.2%}  val {acc:.2%}  {elapsed:.2f}s')
    for dest,src in zip(state(model),saved):
        dest[...] = src
    config = dict(epochs=epochs,lr=lr,bs=bs,augment=augment,optim='Adam',
                  l2=1e-5,schedule='cosine',architecture='CNN' if cnn else 'MLP')
    record(name,config,best,time.perf_counter()-start,best_epoch=best_epoch,
           history=np.asarray(history).tolist())
    return model,np.asarray(history)

def curves(history,name):
    fig,axes = plt.subplots(1,2,figsize=(9,3),layout='constrained')
    for i,ax in enumerate(axes):
        for j,label in [(i,'Training (online)'),(i+2,'Validation')]:
            ax.plot(np.arange(1,len(history)+1),history[:,j],label=label,lw=2)
        ax.set(xlabel='Epoch',ylabel=['Cross-entropy','Accuracy'][i],
               title=name+[' · loss',' · accuracy'][i])
        ax.legend()
    plt.show()
# %%
_, random_hist = fit_np('B1 random',rt,rv,10,.002,augment=False)
_, grouped_hist = fit_np('B1 grouped',tr,va,10,.002,augment=False)
gap = random_hist[-1,3]-grouped_hist[-1,3]
print(f'At epoch 10, random minus grouped = {100*gap:+.2f} percentage points.')
print('The frame split measures recognition of signs seen during training. '
      'The track split tests transfer to new signs.')
dense, dense_hist = fit_np('B1 shifts',tr,va,32,.0025)
curves(dense_hist,'MLP')
# %%
# md
### A compact NumPy CNN
The first stride reduces resolution to 16 by 16. Two pools leave a 4 by 4 map with 32 channels. A dense 128-unit classifier combines evidence across locations. The first kernel still receives gradients, but the training loop skips the derivative with respect to raw pixels. Epoch times include validation.
# %%
conv, conv_hist = fit_np('B2 CNN',tr,va,18,.003,cnn=True)
curves(conv_hist,'NumPy CNN')
print(f'Maximum CPU epoch {conv_hist[:,4].max():.2f} s. '
      f'Under 180 s: {conv_hist[:,4].max()<180}')
