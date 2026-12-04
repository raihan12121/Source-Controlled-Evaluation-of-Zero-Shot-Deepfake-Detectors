# Phase 4 / E5: separability effect within method families (scripts/97_within_family.py)

Slope = change of logit(video AUROC) per +0.1 leak, OLS over the sets of one family, per detector. 'mean' = average over the 24 detectors (the common effect of separability); 'fam8' = average over the one-per-family pool; 'deviation' = a detector's slope minus the mean (detector x separability interaction). Leak values are held fixed.

## Leak = leak v2

### Celeb-DF++ only (same real videos in every set)

| family | sets | leak range | mean slope [identity CI] [+ generators CI] | fam8 slope [id] [+gen] | SD of slopes [id] | detectors whose deviation excludes 0 (id / +gen) |
|---|---|---|---|---|---|---|
| face-swap | 7 | 0.54-0.71 | +0.114 [-0.146, +0.386] [-0.978, +0.803] | +0.173 [-0.130, +0.478] [-1.171, +1.059] | 0.162 [0.148, 0.315] | 1 / 0 of 24 |
| reenact | 14 | 0.57-0.92 | +0.405 [+0.324, +0.513] [+0.215, +0.816] | +0.428 [+0.326, +0.552] [+0.178, +0.920] | 0.176 [0.153, 0.232] | 13 / 6 of 24 |

### All sets of the family (30 test sets + Celeb-DF++)

| family | sets (clusters) | leak range | mean slope [set CI] | LOCO range of mean | fam8 slope [set CI] | detectors whose deviation excludes 0 |
|---|---|---|---|---|---|---|
| face-swap | 18 (5) | 0.54-0.89 | -0.061 [-0.218, +0.069] | -0.074 to -0.021 | -0.094 [-0.263, +0.070] | 9 of 24 |
| reenact | 20 (2) | 0.57-0.95 | +0.336 [+0.151, +0.616] | +0.344 to +0.344 | +0.353 [+0.131, +0.715] | 4 of 24 |

## Leak = leak v1

### Celeb-DF++ only (same real videos in every set)

| family | sets | leak range | mean slope [identity CI] [+ generators CI] | fam8 slope [id] [+gen] | SD of slopes [id] | detectors whose deviation excludes 0 (id / +gen) |
|---|---|---|---|---|---|---|
| face-swap | 7 | 0.51-0.66 | +0.142 [-0.053, +0.340] [-0.756, +0.684] | +0.188 [-0.030, +0.413] [-0.849, +0.898] | 0.106 [0.114, 0.236] | 0 / 0 of 24 |
| reenact | 14 | 0.52-0.95 | +0.292 [+0.218, +0.375] [+0.095, +0.723] | +0.311 [+0.223, +0.413] [+0.063, +0.849] | 0.138 [0.121, 0.181] | 13 / 3 of 24 |

### All sets of the family (30 test sets + Celeb-DF++)

| family | sets (clusters) | leak range | mean slope [set CI] | LOCO range of mean | fam8 slope [set CI] | detectors whose deviation excludes 0 |
|---|---|---|---|---|---|---|
| face-swap | 18 (5) | 0.48-0.91 | -0.050 [-0.168, +0.080] | -0.058 to +0.013 | -0.076 [-0.200, +0.082] | 5 of 24 |
| reenact | 20 (2) | 0.52-0.96 | +0.210 [+0.027, +0.579] | +0.214 to +0.214 | +0.215 [-0.011, +0.660] | 3 of 24 |

## Per-detector slopes, leak v2 (Celeb-DF++ only | all sets)

| detector | face-swap cdf++ | reenact cdf++ | face-swap all | reenact all |
|---|---|---|---|---|
| L14 A1 | +0.448 | +0.478 | +0.057 | +0.419 |
| L14 A2 recon | +0.001 | +0.633 | +0.187 | +0.566 |
| B16 A1 (90ep) | +0.104 | +0.341 | -0.040 | +0.308 |
| B16 A1 (12ep) | +0.102 | +0.255 | -0.062 | +0.269 |
| B16 A2 (12ep) | +0.044 | +0.422 | -0.025 | +0.371 |
| B16 A2f (12ep) | +0.099 | +0.433 | +0.015 | +0.407 |
| Effort | +0.504 | +0.355 | +0.122 | +0.344 |
| Forensics Adapter | +0.208 | +0.207 | -0.168 | +0.214 |
| SBI | -0.007 | +0.178 | -0.368 | +0.150 |
| Xception (DFB-ckpt) | -0.059 | +0.565 | -0.279 | +0.445 |
| UnivFD linear | +0.254 | +0.666 | +0.114 | +0.524 |
| UnivFD kNN | +0.084 | +0.126 | +0.054 | +0.149 |
| DFB ucf | -0.017 | +0.402 | -0.127 | +0.330 |
| DFB srm | -0.062 | +0.657 | -0.168 | +0.473 |
| DFB spsl | +0.002 | +0.315 | -0.183 | +0.261 |
| DFB f3net | +0.053 | +0.575 | -0.103 | +0.398 |
| DFB core | -0.175 | +0.487 | -0.247 | +0.372 |
| DFB recce | +0.005 | +0.686 | -0.091 | +0.461 |
| DFB effnb4 | +0.232 | +0.510 | -0.032 | +0.390 |
| DFB capsule | +0.216 | +0.434 | -0.155 | +0.390 |
| DFB ffd | +0.001 | +0.333 | -0.204 | +0.298 |
| DFB cnnaug | +0.327 | +0.193 | +0.124 | +0.153 |
| DFB meso4 | +0.069 | +0.025 | +0.251 | -0.035 |
| DFB meso4incep | +0.297 | +0.453 | -0.147 | +0.396 |
