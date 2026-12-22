# %%
# md
## B1  /  Differentiation in NumPy
A layer saves the values needed for its local derivative. Each backward pass adds to parameter gradients. The optimiser clears them before the next minibatch. The loss averages across examples exactly once. L2 applies only to weight matrices and convolution kernels.
# %%
class Param:
    def __init__(self, value, decay=False):
        self.value = value
        self.grad = np.zeros_like(value)
        self.decay = decay

class Layer:
    def params(self):
        return [p for p in vars(self).values() if isinstance(p, Param)]

class FullyConnected(Layer):
    def __init__(self, n, m, gen, dtype=np.float32):
        W = gen.standard_normal((n, m)) * np.sqrt(2/n)
        self.W = Param(W.astype(dtype), True)
        self.b = Param(np.zeros(m, dtype))
    def forward(self, x, train=True):
        self.x = x
        return x @ self.W.value + self.b.value
    def backward(self, g):
        self.W.grad += self.x.T @ g
        self.b.grad += g.sum(0)
        return g @ self.W.value.T

class ReLU(Layer):
    def forward(self, x, train=True):
        self.on = x > 0
        return np.maximum(x, 0)
    def backward(self, g):
        return g * self.on

class Dropout(Layer):
    def __init__(self, p, gen):
        assert 0 <= p < 1
        self.p, self.gen, self.fixed = p, gen, None
    def forward(self, x, train=True):
        self.mask = 1.
        if train:
            if self.fixed is None:
                keep = self.gen.random(x.shape) >= self.p
                self.mask = keep.astype(x.dtype) / (1-self.p)
            else:
                self.mask = self.fixed
        return x * self.mask
    def backward(self, g):
        return g * self.mask
# %%
class BatchNorm1d(Layer):
    def __init__(self, n, dtype=np.float32, rate=.1, eps=1e-5):
        self.gamma, self.beta = Param(np.ones(n,dtype)), Param(np.zeros(n,dtype))
        self.mean, self.var = np.zeros(n,dtype), np.ones(n,dtype)
        self.rate, self.eps = rate, eps
    def forward(self, x, train=True):
        self.train = train
        if train:
            m, v = x.mean(0), x.var(0)
            self.mean += self.rate * (m - self.mean)
            self.var += self.rate * (v - self.var)
        else:
            m, v = self.mean, self.var
        self.inv = 1 / np.sqrt(v + self.eps)
        self.z = (x-m) * self.inv
        return self.gamma.value * self.z + self.beta.value
    def backward(self, g):
        self.gamma.grad += (g*self.z).sum(0)
        self.beta.grad += g.sum(0)
        if self.train:
            g = g - g.mean(0) - self.z*(g*self.z).mean(0)
        return self.gamma.value * self.inv * g

def softmax_with_cross_entropy(scores, y):
    shifted = scores - scores.max(1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    rows = np.arange(len(y))
    loss = -logp[rows, y].mean()
    g = np.exp(logp)
    g[rows, y] -= 1
    return loss, g / len(y)

def l2(params, strength, backward=True):
    penalty = 0.
    for p in params:
        if p.decay and strength:
            penalty += .5*strength*np.sum(p.value**2)
            if backward:
                p.grad += strength*p.value
    return penalty
# %%
class Net:
    def __init__(self, *layers):
        self.layers = layers
        self.params = [p for layer in layers for p in layer.params()]
    def zero(self):
        for p in self.params:
            p.grad.fill(0)
    def __call__(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x
    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

def mlp(n=3072, h=H, k=K, p=.25, dtype=np.float32):
    gen = rng()
    return Net(FullyConnected(n,h,gen,dtype), BatchNorm1d(h,dtype),
               ReLU(), Dropout(p,gen), FullyConnected(h,h,gen,dtype),
               BatchNorm1d(h,dtype), ReLU(), FullyConnected(h,k,gen,dtype))

class SGD:
    def __init__(self, params, momentum=.9):
        self.params, self.mu = params, momentum
        self.v = [np.zeros_like(p.value) for p in params]
    def step(self, lr):
        for p, v in zip(self.params, self.v):
            v *= self.mu
            v += p.grad
            p.value -= lr*v

class Adam:
    def __init__(self, params, b1=.9, b2=.999, eps=1e-8):
        self.params, self.b1, self.b2, self.eps = params, b1, b2, eps
        self.t = 0
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]
    def step(self, lr):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m += (1-self.b1)*(p.grad-m)
            v += (1-self.b2)*(p.grad**2-v)
            mh = m/(1-self.b1**self.t)
            vh = v/(1-self.b2**self.t)
            p.value -= lr*mh/(np.sqrt(vh)+self.eps)

def cosine(lr, epoch, epochs):
    return lr*(.03+.97*(1+np.cos(np.pi*epoch/max(1,epochs-1)))/2)
