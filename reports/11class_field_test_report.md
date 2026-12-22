# PlantVillage val vs field_test (64 photos)

Field photos cover 8 of 11 classes. Not measured: Spider_mites, Target_Spot, Not_tomato_leaf. Brackets are 95% bootstrap intervals.

| metric | best: val | best: field |
|---|---|---|
| accuracy, all images | 0.950 | 0.3750 [0.266, 0.500] |
| accuracy, measured classes only | 0.968 | 0.3750 [0.266, 0.500] |
| macro-F1, measured classes only | 0.940 | 0.3861 [0.263, 0.470] |
| gap in accuracy, field minus val |  | -59.3 points |

## Recall by class, worst field recall first

| class | photos | best: field | best: val |
|---|---|---|---|
| Bacterial_spot | 7 | 0/7 = 0.00 | 0.98 |
| Healthy | 8 | 0/8 = 0.00 | 1.00 |
| Mosaic_virus | 10 | 1/10 = 0.10 | 0.95 |
| Leaf_Mold | 6 | 2/6 = 0.33 | 1.00 |
| Early_blight | 9 | 4/9 = 0.44 | 0.78 |
| Late_blight | 9 | 6/9 = 0.67 | 0.94 |
| Septoria_leaf_spot | 10 | 7/10 = 0.70 | 0.96 |
| Yellow_Leaf_Curl_Virus | 5 | 4/5 = 0.80 | 0.99 |
| Spider_mites | 0 | not measured | 0.96 |
| Target_Spot | 0 | not measured | 0.84 |
| Not_tomato_leaf | 0 | not measured | 0.90 |
