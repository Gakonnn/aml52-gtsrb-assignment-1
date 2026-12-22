# %%
# md
## B3  /  The dense network in PyTorch
The reference receives copied weights in output-by-input order. Running variances differ by convention, so both implementations use the actual minibatch. The same scaled Bernoulli mask is applied in the same location. The comparison includes the input and every trainable array.
# %%
class Replay(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer('mask',torch.tensor(mask))
    def forward(self,x):
        return x*self.mask if self.training else x

def compare_mlp():
    gen = rng()
    x = gen.normal(size=(16,3072))
    y = gen.integers(K,size=len(x))
    m = mlp(dtype=float)
    logits = m(x)
    loss, grad = softmax_with_cross_entropy(logits,y)
    dx = m.backward(grad)
    ref = nn.Sequential(nn.Linear(3072,H),nn.BatchNorm1d(H),nn.ReLU(),
                        Replay(m.layers[3].mask),nn.Linear(H,H),nn.BatchNorm1d(H),
                        nn.ReLU(),nn.Linear(H,K)).double().train()
    with torch.no_grad():
        for dst,src in zip(ref.parameters(),m.params,strict=True):
            dst.copy_(torch.tensor(src.value.T))
    xt = torch.tensor(x,requires_grad=True)
    out = ref(xt)
    other = F.cross_entropy(out,torch.tensor(y,dtype=torch.long))
    other.backward()
    agree('logits',logits,out)
    agree('loss',loss,other)
    agree('input',dx,xt.grad)
    for (name,param),p in zip(ref.named_parameters(),m.params,strict=True):
        agree(name,p.grad.T,param.grad)
compare_mlp()
