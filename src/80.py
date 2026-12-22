# %%
# md
## C  /  Bugs I found
**A correlated gradient-check probe.** In my original check I restarted the generator with seed 3061 for both the input and the upstream derivative. In the BatchNorm test this made the two matrices identical. Batch standardisation is nearly invariant to scaling, so this probe gave a tiny derivative and a poor relative difference. The check below reproduces the original choice, then repeats the same calculation with an independent probe. The network seed, objective, step size and tolerance are unchanged.

**The device check was insufficient.** I initially chose MPS whenever PyTorch reported it available. During the first trial of the training forward pass on macOS 14, PyTorch 2.15 terminated at the affine-grid operation with `NSInvalidArgumentException` and `MPSNDArray arrayViewWithShape:strides:`. No minibatch completed. Running the compact classifier on CPU fixed that failure. Its first completed training epoch is printed below. In the separate PyTorch 2.5.1 run, MPS rejected border padding. Clamping sample coordinates to the outer pixel centres with zero padding retained the intended boundary values.
# %%
def probe(seed):
    x = rng().normal(size=(7,5))
    upstream = np.random.default_rng(seed).normal(size=x.shape)
    bn = BatchNorm1d(5,float)
    bn.forward(x)
    dx = bn.backward(upstream)
    try:
        check_array('BN probe '+str(seed),lambda: (bn.forward(x)*upstream).sum(),
                    [(x,dx),(bn.gamma.value,bn.gamma.grad),(bn.beta.value,bn.beta.grad)])
    except AssertionError:
        if seed!=s:
            raise
        print('Original probe fails the tolerance')
probe(s)
probe(s+1)
print(f'CPU fallback epoch 1: CE {deep_hist[0,0]:.4f}, '
      f'train {deep_hist[0,1]:.3%}, validation {deep_hist[0,3]:.3%}')
# %%
# md
### Experiment register
Times include training and any per-epoch validation. A dash means that the run was a memorisation check or a full-data refit. B4 rows use the separate moons holdout. The CSV stores exact hyperparameters and learning curves. Hardware, framework versions and floating-point kernels can affect timings and results even with the same initial seed.
# %%
with LOG.open(encoding='utf-8') as f:
    runs = [r for r in csv.DictReader(f) if r['run'] in {RUN,second_run}]
print('Experiment         change                       validation   time (s)')
for r in runs:
    cfg = json.loads(r['config'])
    val = r['validation_accuracy']
    val = f'{float(val):.3%}' if val else '-'
    change = {'B4 moons':str(cfg.get('widths')),'B1 memorisation':'32 examples',
              'B1 random':'random frames','B1 grouped':'separate tracks',
              'B1 shifts':'translations','B2 CNN':'luminance',
              'B2 colour':'RGB and local detail'}.get(r['task'])
    if change is None:
        change = ('RGB' if r['task']=='B3 torch' else 'detail')+' '+str(cfg['train_size'])
    print(f"{r['task']:18} {change:27} {val:>10} {float(r['seconds']):10.2f}")
print('Logged runs',len(runs))
# %%
# md
### Reproducibility limits
The local Git log records the actual development dates. A single day of work cannot meet the four-day history requirement. The handwritten pages and individual oral defence are separate course requirements.
