# %%
# md
## Findings from the recorded run
**B1.** Random validation looked 8.88 percentage points better than validation on unseen tracks at the same epoch. The memorisation check reached 100% at epoch 4. Recomputing running statistics changed held-out MLP accuracy only slightly. The final MLP cleared the 82% test target.

**B2.** The colour model raised the best grouped accuracy from 87.15% to 91.68%. Its slowest epoch took 8.65 seconds on this laptop, including validation. Its test result cleared 90%. The colour model also changed the batch sizes, width and duration of training. A controlled colour-only comparison would be needed to identify the source of the improvement.

**B3.** The ensemble without threshold adjustment reached 97.743% test accuracy. The rule selected for macro recall on validation reached 97.221%. Both fell short of 98.85%. The adjustment corrected 56 errors and introduced 122. It improved balanced accuracy by 0.348 percentage points. The weakest five original classes shared no IDs with the rarest five. The weakest group's mean recall improved from 91.25% to 94.81%, although classes 11 and 38 lost recall. Difficulty depends on appearance as well as frequency.
# %%
print('Pair    train counts    plain errors    adjusted errors')
for u,v in zip(*pairs):
    print(f'{u:2}->{v:2}   {freq[u]:4} / {freq[v]:4}       {cm0[u,v]:4}            {cm1[u,v]:4}')
print('Unadjusted test errors',int((before!=test_y).sum()))
print('Thresholded test errors',int((after!=test_y).sum()))
# %%
# md
**Priority road to roundabout.** The diamond is recognisable to a person, but its corners and border are blurred on several frames. Examples 2674, 4019 and 12398 have weak colour contrast. In 1490 the background and occlusion interfere with the outline. The wrong class is much rarer. The paired counts above separate existing mistakes from the change in the decision rule. The pictures alone cannot establish which pixels drove the model.

**Priority at a junction to ice or snow.** Both signs use a triangular warning border. The interior symbol distinguishes them. In examples 365, 2357 and 9064 the dark sign is silhouetted against a bright sky. Its interior has little contrast, even though the mean brightness over the crop is high. In 7302 the inner symbol is blurred. Several frames look almost identical, so the number of mistakes can exceed the number of distinct difficult signs.

**B4.** The shallow models ended with 34, 392 and 3,848 sampled regions. The two-layer network ended with 375 and matched the 32-unit shallow model's holdout accuracy. Increasing width produced more regions here. Splitting 32 units between two layers did not give more final regions on this grid. The affine reconstruction agreed to floating-point precision.
