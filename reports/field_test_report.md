# PlantVillage val vs field_test (64 photos)

Field photos cover 8 of 10 classes. Not measured: Spider_mites, Target_Spot. Brackets are 95% bootstrap intervals.

| metric | baseline: val | baseline: field | best: val | best: field |
|---|---|---|---|---|
| accuracy, all images | 0.939 | 0.2969 [0.188, 0.422] | 0.951 | 0.5781 [0.453, 0.703] |
| accuracy, measured classes only | 0.939 | 0.2969 [0.188, 0.422] | 0.961 | 0.5781 [0.453, 0.703] |
| macro-F1, measured classes only | 0.928 | 0.2232 [0.114, 0.296] | 0.942 | 0.5631 [0.426, 0.673] |
| gap in accuracy, field minus val |  | -64.3 points |  | -38.2 points |

## Recall by class, worst field recall first

| class | photos | baseline: field | best: field | baseline: val | best: val |
|---|---|---|---|---|---|
| Mosaic_virus | 10 | 0/10 = 0.00 | 2/10 = 0.20 | 0.92 | 0.93 |
| Bacterial_spot | 7 | 0/7 = 0.00 | 3/7 = 0.43 | 0.97 | 0.96 |
| Healthy | 8 | 0/8 = 0.00 | 4/8 = 0.50 | 0.89 | 1.00 |
| Leaf_Mold | 6 | 0/6 = 0.00 | 4/6 = 0.67 | 0.99 | 0.99 |
| Septoria_leaf_spot | 10 | 3/10 = 0.30 | 7/10 = 0.70 | 0.84 | 0.96 |
| Yellow_Leaf_Curl_Virus | 5 | 2/5 = 0.40 | 4/5 = 0.80 | 0.98 | 0.99 |
| Late_blight | 9 | 6/9 = 0.67 | 7/9 = 0.78 | 0.94 | 0.93 |
| Early_blight | 9 | 8/9 = 0.89 | 6/9 = 0.67 | 0.84 | 0.78 |
| Spider_mites | 0 | not measured | not measured | 0.91 | 0.92 |
| Target_Spot | 0 | not measured | not measured | 0.98 | 0.89 |

Paired disagreement, A = baseline, B = best (n = 64):
- A right, B wrong: 2
- A wrong, B right: 20
- McNemar exact p = 0.000121
