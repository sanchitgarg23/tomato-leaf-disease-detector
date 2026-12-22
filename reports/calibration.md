# Calibration of best.pt

Temperature fitted on real_val: **T = 0.908** (sharpens the probabilities).

ECE uses 15 bins. 'Answered' is the share of images whose top-1 probability reaches 0.6; 'right when answered' is the accuracy on those.

| split | images | ECE before | ECE after | answered before | right when answered, before | answered after | right when answered, after |
|---|---|---|---|---|---|---|---|
| val | 2742 | 0.127 | 0.096 | 88% | 99% | 90% | 98% |
| real_val (fit) | 128 | 0.111 | 0.119 | 34% | 77% | 39% | 74% |
| test | 2714 | 0.121 | 0.090 | 86% | 98% | 88% | 98% |
| field_test | 64 | 0.098 | 0.124 | 36% | 87% | 39% | 88% |
