# PlantVillage val vs field_test (64 photos)

Field photos cover 8 of 10 classes. Not measured: Spider_mites, Target_Spot. Brackets are 95% bootstrap intervals.

| metric | unfreeze: val | unfreeze: field | bg: val | bg: field | real: val | real: field | bg_real: val | bg_real: field |
|---|---|---|---|---|---|---|---|---|
| accuracy, all images | 0.974 | 0.3906 [0.266, 0.500] | 0.961 | 0.4531 [0.328, 0.562] | 0.957 | 0.6094 [0.484, 0.734] | 0.951 | 0.5781 [0.453, 0.703] |
| accuracy, measured classes only | 0.975 | 0.3906 [0.266, 0.500] | 0.971 | 0.4531 [0.328, 0.562] | 0.959 | 0.6094 [0.484, 0.734] | 0.961 | 0.5781 [0.453, 0.703] |
| macro-F1, measured classes only | 0.968 | 0.3100 [0.196, 0.405] | 0.955 | 0.4093 [0.279, 0.516] | 0.945 | 0.6052 [0.466, 0.712] | 0.942 | 0.5631 [0.426, 0.673] |
| gap in accuracy, field minus val |  | -58.5 points |  | -51.7 points |  | -35.0 points |  | -38.2 points |

## Recall by class, worst field recall first

| class | photos | unfreeze: field | bg: field | real: field | bg_real: field | unfreeze: val | bg: val | real: val | bg_real: val |
|---|---|---|---|---|---|---|---|---|---|
| Mosaic_virus | 10 | 0/10 = 0.00 | 1/10 = 0.10 | 2/10 = 0.20 | 2/10 = 0.20 | 0.95 | 0.93 | 0.95 | 0.93 |
| Healthy | 8 | 1/8 = 0.12 | 2/8 = 0.25 | 5/8 = 0.62 | 4/8 = 0.50 | 1.00 | 1.00 | 1.00 | 1.00 |
| Bacterial_spot | 7 | 2/7 = 0.29 | 2/7 = 0.29 | 4/7 = 0.57 | 3/7 = 0.43 | 0.99 | 0.98 | 0.96 | 0.96 |
| Leaf_Mold | 6 | 0/6 = 0.00 | 1/6 = 0.17 | 5/6 = 0.83 | 4/6 = 0.67 | 1.00 | 0.99 | 0.99 | 0.99 |
| Late_blight | 9 | 5/9 = 0.56 | 6/9 = 0.67 | 5/9 = 0.56 | 7/9 = 0.78 | 0.95 | 0.96 | 0.92 | 0.93 |
| Yellow_Leaf_Curl_Virus | 5 | 2/5 = 0.40 | 3/5 = 0.60 | 4/5 = 0.80 | 4/5 = 0.80 | 0.99 | 0.99 | 0.99 | 0.99 |
| Septoria_leaf_spot | 10 | 6/10 = 0.60 | 8/10 = 0.80 | 8/10 = 0.80 | 7/10 = 0.70 | 0.97 | 0.95 | 0.95 | 0.96 |
| Early_blight | 9 | 9/9 = 1.00 | 6/9 = 0.67 | 6/9 = 0.67 | 6/9 = 0.67 | 0.86 | 0.83 | 0.78 | 0.78 |
| Spider_mites | 0 | not measured | not measured | not measured | not measured | 0.97 | 0.94 | 0.95 | 0.92 |
| Target_Spot | 0 | not measured | not measured | not measured | not measured | 0.96 | 0.89 | 0.94 | 0.89 |

Paired disagreement, A = unfreeze, B = bg (n = 64):
- A right, B wrong: 4
- A wrong, B right: 8
- McNemar exact p = 0.388

Paired disagreement, A = unfreeze, B = real (n = 64):
- A right, B wrong: 4
- A wrong, B right: 18
- McNemar exact p = 0.00434

Paired disagreement, A = unfreeze, B = bg_real (n = 64):
- A right, B wrong: 4
- A wrong, B right: 16
- McNemar exact p = 0.0118

Paired disagreement, A = bg, B = real (n = 64):
- A right, B wrong: 4
- A wrong, B right: 14
- McNemar exact p = 0.0309

Paired disagreement, A = bg, B = bg_real (n = 64):
- A right, B wrong: 2
- A wrong, B right: 10
- McNemar exact p = 0.0386

Paired disagreement, A = real, B = bg_real (n = 64):
- A right, B wrong: 6
- A wrong, B right: 4
- McNemar exact p = 0.754
