# %%
# md
### Central differences
For a layer I scalarise its output with a fixed random upstream tensor. For a network I differentiate the mean cross-entropy plus L2 directly. Both perturbations reuse the same dropout mask. All coordinates of the small cases are checked, including the input. I use absolute error for derivatives below 1e-6.
# %%
def check_array(name, objective, pairs, step=1e-5):
    rel, small, total = 0., 0., 0
    for arr, grad in pairs:
        numeric = np.empty_like(arr)
        for index in np.ndindex(arr.shape):
            old = arr[index]
            arr[index] = old + step
            plus = objective()
            arr[index] = old - step
            minus = objective()
            arr[index] = old
            numeric[index] = (plus-minus)/(2*step)
        diff = np.abs(numeric-grad)
        scale = np.abs(numeric) + np.abs(grad)
        use = scale >= 2e-6
        rel = max(rel, np.max(diff[use]/scale[use], initial=0.))
        small = max(small, np.max(diff[~use], initial=0.))
        total += arr.size
        assert np.isfinite(numeric).all() and np.isfinite(grad).all()
    print(f'{name:20} {total:5}   rel {rel:.3e}   near-zero abs {small:.3e}')
    assert rel < 1e-5 and small < 1e-7, name

def check_layer(layer, x, train=True):
    z = layer.forward(x, train)
    g = np.random.default_rng(s+1).normal(size=z.shape)
    if isinstance(layer, Dropout) and train:
        layer.fixed = layer.mask.copy()
    dx = layer.backward(g)
    pairs = [(x,dx)] + [(p.value, p.grad.copy()) for p in layer.params()]
    check_array(type(layer).__name__, lambda: (g*layer.forward(x,train)).sum(), pairs)

def check_net(model, x, y):
    model.zero()
    loss, g = softmax_with_cross_entropy(model(x), y)
    for layer in model.layers:
        if isinstance(layer, Dropout):
            layer.fixed = layer.mask.copy()
    dx = model.backward(g)
    l2(model.params, .003)
    def objective():
        return softmax_with_cross_entropy(model(x), y)[0]+l2(model.params,.003,False)
    check_array('complete model', objective,
                [(x,dx)]+[(p.value,p.grad.copy()) for p in model.params])

gen = rng()
x0 = gen.normal(size=(7,5))
check_layer(FullyConnected(5,4,gen,float), x0)
check_layer(ReLU(),x0)
check_layer(Dropout(.25,gen),x0)
check_layer(BatchNorm1d(5,float),x0)
check_layer(BatchNorm1d(5,float),x0,False)
y0 = np.arange(7)%3
check_array('softmax + CE',lambda: softmax_with_cross_entropy(x0,y0)[0],
            [(x0,softmax_with_cross_entropy(x0,y0)[1])])
tiny = mlp(5,6,3,dtype=float)
check_net(tiny,x0,y0)
for i in (0,4):
    print('FC bias', i, 'max |grad|', abs(tiny.layers[i].b.grad).max())
for opt in (SGD, Adam):
    q = Param(np.array([1.]))
    q.grad[:] = 2.
    o = opt([q])
    o.step(.1)
    o.step(.1)
    np.testing.assert_allclose(q.value, [.42 if opt==SGD else .8])
assert np.isfinite(softmax_with_cross_entropy(np.array([[1e4,-1e4]]),[1])[0])
# %%
# md
The first two FC biases have zero data gradient in training. Adding a constant per feature shifts the minibatch mean by exactly the same amount. Centering cancels the shift, so only floating-point residue remains. The output bias has no following BN. A dropped or inactive unit can also have a zero local derivative on one batch, which need not persist on another batch.
