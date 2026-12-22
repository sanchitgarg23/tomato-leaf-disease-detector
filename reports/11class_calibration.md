# Calibration of best.pt

Temperature fitted on real_val: **T = 0.742** (sharpens the probabilities).

ECE uses 15 bins. 'Answered' is the share of images whose top-1 probability reaches 0.6; 'right when answered' is the accuracy on those.

| split | images | ECE before | ECE after | answered before | right when answered, before | answered after | right when answered, after |
|---|---|---|---|---|---|---|---|
| val | 3125 | 0.141 | 0.057 | 85% | 99% | 92% | 98% |
| real_val (fit) | 511 | 0.108 | 0.040 | 63% | 93% | 79% | 88% |
| test | 2714 | 0.133 | 0.050 | 86% | 99% | 91% | 97% |
| field_test | 64 | 0.197 | 0.267 | 38% | 62% | 52% | 55% |
