# %%
# md
### Checking the final minibatch
Slicing the shuffled training set into groups of 256 leaves just two examples in the last update. Batch normalisation gives that batch the same running-statistics weight as a full batch. The swings in validation accuracy made this a concern. The colour CNN distributes the samples evenly across updates. For the original MLP and compact PyTorch network I can separately test the effect of recalculating running statistics without changing weights. This is a diagnostic of the final statistics. It cannot undo earlier optimisation steps.
# %%
import copy
print('Old final batch',len(tr)%256)
groups = np.array_split(rng().permutation(tr),(len(tr)+255)//256)
print('Rebalanced batch range',min(map(len,groups)),max(map(len,groups)))

def recalibrate_np(src):
    # Start from a fresh model and copy only parameters and BN buffers.
    m = mlp()
    for dst,old in zip(state(m),state(src)):
        dst[...] = old
    for i,idx in enumerate(groups):
        z = features(X[idx],False)
        for layer in m.layers:
            if isinstance(layer,BatchNorm1d):
                layer.rate = 1/(i+1)
                z = layer.forward(z,True)
            else:
                z = layer.forward(z,False)
    return m

@torch.no_grad()
def recalibrate_torch(src,idx):
    model = copy.deepcopy(src).eval()
    for layer in model.modules():
        if isinstance(layer,(nn.BatchNorm1d,nn.BatchNorm2d)):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    for ids in np.array_split(rng().permutation(idx),(len(idx)+255)//256):
        model(tensor_batch(X[ids]))
    return model.eval()

def v_accuracy(z):
    return (z.argmax(1)==Y[va]).mean()
cal_dense = recalibrate_np(dense)
old_np = v_accuracy(predict_np(dense,X[va],False))
new_np = v_accuracy(predict_np(cal_dense,X[va],False))
print(f'MLP grouped accuracy before {old_np:.3%}, after {new_np:.3%}')
if new_np>old_np:
    dense = cal_dense
cal_deep = recalibrate_torch(deep,tr)
cal_logits = torch_scores(cal_deep,X[va],True)
print(f'Compact CNN with scale averaging before {v_accuracy(valid_logits):.3%}, '
      f'after {v_accuracy(cal_logits):.3%}')
if v_accuracy(cal_logits)>v_accuracy(valid_logits):
    valid_logits = cal_logits
    final_net = recalibrate_torch(final_net,np.arange(len(Y)))
