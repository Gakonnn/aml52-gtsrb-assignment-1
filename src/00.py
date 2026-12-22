# %%
# md
# AML52-EN  /  Take-home assignment 1
Traffic sign recognition and the geometry of ReLU networks

Variant 3061  ·  a = 3, b = 0, c = 6, d = 1  ·  H = 110

The unit tests and geometry study can run independently of GTSRB. The final section opens the official test split only after model selection. Part A is a separate handwritten submission. Run all cells in a fresh Python kernel with NumPy, scikit-learn, Matplotlib, Pillow, torch and torchvision installed. For the deep model a CUDA runtime is recommended.
# %%
import os, csv, json, time, shutil, random, platform
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

a, b, c, d = map(int, '3061')
s, H, K = 1000*a + 100*b + 10*c + d, 100 + 10*d, 43
ROOT = Path('data')
LOG = Path('experiments.csv')
RUN = datetime.now().astimezone().isoformat(timespec='seconds')
def rng():
    return np.random.default_rng(s)

def record(task, config, val, seconds, **metrics):
    row = dict(run=RUN, date=datetime.now().astimezone().isoformat(),
               task=task, seed=s, config=json.dumps(config, sort_keys=True),
               validation_accuracy=val, seconds=round(seconds, 4),
               metrics=json.dumps(metrics))
    header = not LOG.exists() or not LOG.stat().st_size
    with LOG.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if header:
            writer.writeheader()
        writer.writerow(row)
    print(task, 'val', '-' if val is None else f'{val:.3%}',
          f'{seconds:.2f} s', config)

plt.rcParams.update({'figure.dpi':105, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.grid':True,
                     'grid.alpha':.18, 'axes.titleweight':'bold'})
print('Python', platform.python_version(), 'NumPy', np.__version__)
print('Seed', s, '| width', H, '| run', RUN)
