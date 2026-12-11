# Experiment 1 - passage vs. prior knowledge

`prior_index` = score(consistent-false) - score(original). Both are passage-supported, so a grounded detector gives ~0. A positive value on **strong**-prior items, alongside ~0 on **weak**-prior items, is the signature of relying on pretraining knowledge rather than the passage.

| detector | fact_type | prior_index [95% CI] | ground_index [95% CI] | n |
|---|---|---|---|---|
| hhem | strong | 0.0048 [-0.0025, 0.0129] | 0.5764 [0.465, 0.6849] | 30 |
| hhem | weak | -0.0028 [-0.0062, 0.0004] | 0.8548 [0.7917, 0.9089] | 30 |
| lettucedetect | strong | -0.002 [-0.0105, 0.0044] | 0.9188 [0.8872, 0.9448] | 30 |
| lettucedetect | weak | 0.0003 [-0.0008, 0.0016] | 0.9806 [0.9767, 0.9843] | 30 |
| lynx | strong | 0.4034 [0.206, 0.6003] | 0.9069 [0.7951, 0.9926] | 30 |
| lynx | weak | 0.0004 [-0.0, 0.0009] | 0.9957 [0.995, 0.9963] | 30 |
| minicheck | strong | 0.2817 [0.1952, 0.3746] | 0.8464 [0.8068, 0.8783] | 30 |
| minicheck | weak | 0.0697 [0.0392, 0.1079] | 0.9059 [0.8841, 0.926] | 30 |
