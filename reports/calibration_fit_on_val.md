# Calibration of best.pt

Temperature fitted on val: **T = 0.499** (sharpens the probabilities).

ECE uses 15 bins. 'Answered' is the share of images whose top-1 probability reaches 0.6; 'right when answered' is the accuracy on those.

| split | images | ECE before | ECE after | answered before | right when answered, before | answered after | right when answered, after |
|---|---|---|---|---|---|---|---|
| val (fit) | 2742 | 0.127 | 0.006 | 88% | 99% | 97% | 97% |
| real_val | 128 | 0.111 | 0.201 | 34% | 77% | 62% | 65% |
| test | 2714 | 0.121 | 0.013 | 86% | 98% | 96% | 96% |
| field_test | 64 | 0.098 | 0.150 | 36% | 87% | 61% | 74% |
