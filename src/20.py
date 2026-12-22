# %%
# md
## B2  /  Convolution and pooling
Images in the NumPy CNN use NHWC order. Each row of the patch matrix holds one receptive field. Its product with the flattened kernel bank produces all output channels. The adjoint sums overlapping patches. The two loops in col2im visit kernel offsets only, processing every image and spatial position simultaneously.
# %%
class Conv2d(Layer):
    def __init__(self, ci, co, k, gen, stride=1, padding=0, dtype=np.float32):
        self.k, self.s, self.p = k, stride, padding
        w = gen.normal(0,np.sqrt(2/(k*k*ci)),(k,k,ci,co))
        self.W = Param(w.astype(dtype),True)
        self.b = Param(np.zeros(co,dtype))
    def forward(self, x, train=True):
        k,s,p = self.k,self.s,self.p
        if p:
            x = np.pad(x, ((0,0),(p,p),(p,p),(0,0)))
        self.shape = x.shape
        view = np.lib.stride_tricks.sliding_window_view(x,(k,k),axis=(1,2))
        patches = view[:,::s,::s].transpose(0,1,2,4,5,3)
        n,h,w = patches.shape[:3]
        self.col = np.ascontiguousarray(patches).reshape(n*h*w,-1)
        out = self.col @ self.W.value.reshape(self.col.shape[1],-1)
        return (out + self.b.value).reshape(n,h,w,-1)
    def backward(self, g, need_input=True):
        k,s,p = self.k,self.s,self.p
        n,h,w,co = g.shape
        dy = g.reshape(-1,co)
        self.b.grad += dy.sum(0)
        self.W.grad += (self.col.T @ dy).reshape(self.W.value.shape)
        if not need_input:
            return
        dc = (dy @ self.W.value.reshape(-1,co).T).reshape(n,h,w,k,k,-1)
        dx = np.zeros(self.shape,dtype=g.dtype)
        for u in range(k):
            for v in range(k):
                dx[:,u:u+s*h:s,v:v+s*w:s] += dc[:,:,:,u,v,:]
        return dx[:,p:-p,p:-p] if p else dx

class MaxPool2d(Layer):
    """Non-overlapping 2 by 2 windows on even-sized feature maps."""
    def forward(self,x,train=True):
        n,h,w,c = self.shape = x.shape
        assert h%2 == w%2 == 0
        self.blocks = x.reshape(n,h//2,2,w//2,2,c)
        self.out = self.blocks.max(axis=(2,4))
        return self.out
    def backward(self,g):
        winners = self.blocks == self.out[:,:,None,:,None,:]
        count = winners.sum((2,4),dtype=g.dtype)
        return (winners*(g/count)[:,:,None,:,None,:]).reshape(self.shape)

class Flatten(Layer):
    def forward(self,x,train=True):
        self.shape = x.shape
        return x.reshape(len(x),-1)
    def backward(self,g):
        return g.reshape(self.shape)
# %%
gen = rng()
xc = gen.normal(size=(2,6,8,2))
check_layer(Conv2d(2,3,3,gen,stride=2,padding=1,dtype=float),xc)
check_layer(Conv2d(2,2,2,gen,dtype=float),xc)
check_layer(MaxPool2d(),xc)
check_layer(Flatten(),xc)
mini_cnn = Net(Conv2d(2,3,3,gen,padding=1,dtype=float),ReLU(),
               MaxPool2d(),Flatten(),FullyConnected(36,3,gen,float))
check_net(mini_cnn,xc,np.array([0,2]))
# %%
import torch
from torch import nn
import torch.nn.functional as F
import torchvision
torch.set_num_threads(min(4,os.cpu_count() or 1))
device = ('cuda' if torch.cuda.is_available() else
          'mps' if torch.backends.mps.is_available() else 'cpu')
print('torch',torch.__version__,'torchvision',torchvision.__version__,device)

def agree(name,left,right):
    err = np.max(np.abs(left-right.detach().cpu().numpy()))
    print(f'{name:22} max abs {err:.3e}')
    assert err <= 1e-6

def conv_reference():
    gen = rng()
    x = gen.normal(size=(3,9,8,2))
    layer = Conv2d(2,4,3,gen,2,1,float)
    z = layer.forward(x)
    g = gen.normal(size=z.shape)
    dx = layer.backward(g)
    xt, wt, bt = [torch.tensor(v,requires_grad=True)
                  for v in (x,layer.W.value,layer.b.value)]
    yt = F.conv2d(xt.permute(0,3,1,2),wt.permute(3,2,0,1),bt,
                  stride=2,padding=1).permute(0,2,3,1)
    yt.backward(torch.tensor(g))
    for key,u,v in [('conv output',z,yt),('input',dx,xt.grad),
                    ('kernel',layer.W.grad,wt.grad),('bias',layer.b.grad,bt.grad)]:
        agree(key,u,v)
conv_reference()
