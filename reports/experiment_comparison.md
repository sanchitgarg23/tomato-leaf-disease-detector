| val metric | baseline | soft | full unfreeze | full unfreeze, original aug |
|---|---|---|---|---|
| val accuracy | 0.9395 | 0.9420 | 0.9741 | 0.9737 |
| val macro-F1 | 0.9203 | 0.9124 | 0.9675 | 0.9673 |
| train accuracy (no aug) | 0.9616 | 0.9732 | 0.9894 | 0.9858 |
| train macro-F1 (no aug) | 0.9546 | 0.9634 | 0.9870 | 0.9830 |
| final train loss | 0.9509 | 0.6459 | 0.6156 | 0.6655 |
| best epoch / total | 8 / 10 | 8 / 10 | 18 / 18 | 16 / 18 |
| minutes on M3 Pro | 5 | 5 | 20 | 23 |
| F1 Bacterial_spot | 0.969 | 0.972 | 0.977 | 0.984 |
| F1 Early_blight | 0.874 | 0.835 | 0.903 | 0.911 |
| F1 Late_blight | 0.939 | 0.940 | 0.949 | 0.958 |
| F1 Leaf_Mold | 0.953 | 0.937 | 0.997 | 0.993 |
| F1 Septoria_leaf_spot | 0.901 | 0.910 | 0.974 | 0.964 |
| F1 Spider_mites | 0.931 | 0.933 | 0.978 | 0.972 |
| F1 Target_Spot | 0.852 | 0.881 | 0.956 | 0.946 |
| F1 Yellow_Leaf_Curl_Virus | 0.992 | 0.994 | 0.994 | 0.995 |
| F1 Mosaic_virus | 0.876 | 0.783 | 0.972 | 0.979 |
| F1 Healthy | 0.917 | 0.938 | 0.975 | 0.969 |

Validation split only; test not touched. Train loss is not comparable between baseline and the others (augmentation and class weighting differ). The original-aug run shared the machine with other jobs for a few epochs, so its minutes are inflated.
