# %%
# md
## Model selection  /  Locking the decision rule
I compare mixtures of the two classifiers on validation tracks. To keep different logit scales from dominating, I average probabilities and take logs before adjusting class thresholds. The mixture is selected for accuracy, then the threshold for macro recall. I report both zero and the best positive adjustment for a controlled comparison. The primary rule keeps the adjustment only if it improves validation macro recall.
# %%
def prob(z):
    e = np.exp(z-z.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True)

def mixture(rgb,detail_z,weight):
    return np.log(np.maximum((1-weight)*prob(rgb)+weight*prob(detail_z),1e-30))

candidates = [0,.25,.5,.75,1.]
accs = []
for w in candidates:
    q = mixture(valid_logits,detail_val,w)
    accs.append((q.argmax(1)==Y[va]).mean())
    print(f'Detail weight {w:.2f}  grouped accuracy {accs[-1]:.3%}')
weight = candidates[np.argmax(accs)]
val_mix = mixture(valid_logits,detail_val,weight)
bal = [balanced_accuracy_score(Y[va],(val_mix-t*prior(Y[tr])).argmax(1))
       for t in options]
positive = float(options[1+np.argmax(bal[1:])])
locked = positive if max(bal[1:])>bal[0] else 0.
print('Validation macro recall by tau',dict(zip(options.tolist(),np.round(bal,5).tolist())))
print('Weight',weight,'| positive comparison',positive,'| primary tau',locked)
# %%
# md
## Final evaluation  /  Official test split
All parameter updates and validation choices are complete. The table uses the same 12,630 test images for each model. A target is tested before rounding. The validation models use fewer physical signs than the full PyTorch refits, so architecture alone cannot explain the differences.
# %%
test_x,test_y = load_signs('test')
dense_pred = predict_np(dense,test_x,False).argmax(1)
cnn_pred = (colour_predict(colour,test_x) if use_colour
            else predict_np(conv,test_x,True)).argmax(1)
raw_t = torch_scores(final_net,test_x,True)
extra_t = detail_scores(detail,test_x,True)
mix = mixture(raw_t,extra_t,weight)
before = mix.argmax(1)
after = (mix-positive*prior(Y)).argmax(1)
primary = after if locked>0 else before
print('Model            correct      test       target     status')
for name,p,target in [('B1 MLP',dense_pred,.82),('B2 CNN',cnn_pred,.90),
                      ('B3 PyTorch',primary,.9885)]:
    acc = (p==test_y).mean()
    print(f'{name:<15} {(p==test_y).sum():6}    {acc:8.3%}    {target:7.2%}     '
          f'{"met" if acc>=target else "below"}')
print('PyTorch errors',int((primary!=test_y).sum()),
      '| maximum errors allowed',int(len(test_y)*(1-.9885)))
# %%
# md
### Class imbalance
The five rarest labels come from the full training counts, with ties broken by increasing class ID. The five weakest are chosen by baseline test recall and held fixed for the paired comparison. I also report the weakest IDs after adjustment. This is descriptive error analysis. It does not feed back into model selection.
# %%
names = ['20 km/h','30 km/h','50 km/h','60 km/h','70 km/h','80 km/h',
         'End 80','100 km/h','120 km/h','No passing','No truck passing',
         'Priority at junction','Priority road','Yield','Stop','No vehicles',
         'No trucks','No entry','General caution','Curve left','Curve right',
         'Double curve','Bumpy road','Slippery road','Narrows right','Road work',
         'Signals','Pedestrians','Children','Bicycles','Ice or snow',
         'Wild animals','End restrictions','Turn right','Turn left','Straight',
         'Straight or right','Straight or left','Keep right','Keep left',
         'Roundabout','End no passing','End no truck passing']
def recall(cm):
    return cm.diagonal()/cm.sum(1)

def bottom(x):
    return np.argsort(x,kind='stable')[:5]
cm0,cm1 = [confusion_matrix(test_y,p,labels=np.arange(K)) for p in (before,after)]
freq = np.bincount(Y)
r0,r1 = recall(cm0),recall(cm1)
rare,weak = bottom(freq),bottom(r0)
for label,p,r in [('Plain',before,r0),('Adjusted',after,r1)]:
    print(f'{label:10} accuracy {(p==test_y).mean():.3%}   balanced {r.mean():.3%}')
    print('Weakest IDs',bottom(r))
for title,ids in [('Rarest',rare),('Baseline weakest',weak)]:
    print(f'\n{title}      mean {r0[ids].mean():.2%} -> {r1[ids].mean():.2%}')
    print('ID   name                     n train  n test    plain   adjusted    delta pp')
    for i in ids:
        print(f'{i:2}   {names[i]:23} {freq[i]:6} {cm0[i].sum():7}  '
              f'{r0[i]:7.2%}   {r1[i]:7.2%}    {100*(r1[i]-r0[i]):+6.2f}')
print('Overlap of rare and weak',np.intersect1d(rare,weak).tolist())
print('Balanced accuracy change (pp)',round(100*(r1.mean()-r0.mean()),3))
print('New errors',np.sum((before==test_y)&(after!=test_y)),
      '| corrected errors',np.sum((before!=test_y)&(after==test_y)))
# %%
cm = confusion_matrix(test_y,primary,labels=np.arange(K))
fig,ax = plt.subplots(figsize=(8.4,7.4),layout='constrained')
im = ax.imshow(100*cm/cm.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=100)
ax.grid(False)
ax.set(xlabel='Predicted class ID',ylabel='True class ID',
       title='PyTorch · test confusion matrix by true class')
ax.set_xticks(np.arange(K))
ax.set_yticks(np.arange(K))
ax.tick_params(labelsize=6.5)
fig.colorbar(im,ax=ax,shrink=.8,label='Share of true class (%)')
for u,v in np.argwhere(cm>0):
    if u!=v and cm[u,v]>=2:
        ax.text(v,u,str(cm[u,v]),ha='center',va='center',fontsize=5.5,color='#992c15')
plt.show()
print('Off-diagonal annotations show raw counts of at least two errors.')
# %%
errors = cm.copy()
np.fill_diagonal(errors,0)
pairs = np.unravel_index(np.argsort(-errors.ravel(),kind='stable')[:2],cm.shape)
for u,v in zip(*pairs):
    ids = np.flatnonzero((test_y==u)&(primary==v))
    print(f'{u} {names[u]} -> {v} {names[v]}: {len(ids)} errors of {cm[u].sum()}')
    selected = ids[np.linspace(0,len(ids)-1,min(10,len(ids)),dtype=int)]
    fig,axes = plt.subplots(2,5,figsize=(8.6,3.8),layout='constrained')
    fig.suptitle(f'True {u} · {names[u]}   /   predicted {v} · {names[v]}')
    for ax in axes.flat:
        ax.axis('off')
    for ax,j in zip(axes.flat,selected):
        ax.imshow(test_x[j],interpolation='nearest')
        ax.set_title(f'Test {j}',fontsize=9)
    plt.show()
    if len(ids)<10:
        print('All distinct errors shown. This pair has fewer than ten examples.')
    print('Mean brightness of errors vs entire true class',
          round(float(test_x[ids].mean()),1),round(float(test_x[test_y==u].mean()),1))
# %%
# md
Class prevalence affects how often the model sees a sign, while visual ambiguity affects how much evidence is available in each image. At 32 by 32 pixels, one digit or arrow can be decisive. A prior adjustment changes a decision boundary without restoring blurred or occluded detail. The paired counts above show both the gains and the cost.
