# Results

Every number here is computed by `src/report.py` from `results/preds`.

## Test year 2026 (cut on 2025-12-15)

### lapse

Will a crate that others depend on go a year without a release? 37,058 test crates.

| features                         | model                        |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:---------------------------------|:-----------------------------|--------:|-------:|--------:|---------:|---------:|
| none                             | base rate / median           |  0.5000 | 0.4143 |  0.2500 |   0.2760 |          |
| the crate's earlier labels       | their mean                   |  0.6177 | 0.4906 |  0.6400 |   0.6470 |          |
| one column                       | days since last release      |  0.7483 | 0.6400 |  0.6200 |   0.7410 |          |
| one column, picked on validation | its rank                     |  0.7541 | 0.6082 |  0.4900 |   0.5290 |          |
| the graph itself                 | GraphSAGE (RelArena default) |  0.7968 | 0.6987 |  0.9400 |   0.7710 |          |
| hand-built SQL                   | LightGBM, tuned              |  0.8352 | 0.7671 |  0.9900 |   0.9370 |          |
| TabPFN-Rel's, plain schema       | LightGBM, tuned              |  0.8274 | 0.7581 |  1.0000 |   0.9390 |          |
| TabPFN-Rel's, unrolled schema    | LightGBM, tuned              |  0.8345 | 0.7729 |  0.9900 |   0.9650 |          |
| TabPFN-Rel's, plain schema       | TabPFN-Rel                   |  0.8390 | 0.7767 |  0.9600 |   0.9570 |  123,997 |
| TabPFN-Rel's, unrolled schema    | TabPFN-Rel                   |  0.8424 | 0.7801 |  0.9700 |   0.9630 |  156,964 |
| hand-built SQL                   | TabPFN-4                     |  0.8477 | 0.7875 |  0.9900 |   0.9670 |   81,661 |

Paired bootstrap over the test crates, 2,000 resamples:

| comparison                                               |   auroc difference |   95% low |   95% high |
|:---------------------------------------------------------|-------------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |            +0.0034 |   +0.0026 |    +0.0042 |
| unrolled schema against plain schema (LightGBM)          |            +0.0071 |   +0.0059 |    +0.0082 |
| TabPFN-Rel against hand-built SQL + LightGBM             |            +0.0072 |   +0.0052 |    +0.0093 |
| TabPFN-4 against LightGBM, same synthesised columns      |            +0.0079 |   +0.0062 |    +0.0097 |
| TabPFN-4 against LightGBM, same hand-built columns       |            +0.0126 |   +0.0108 |    +0.0143 |
| synthesised against hand-built columns, both in TabPFN-4 |            -0.0053 |   -0.0068 |    -0.0038 |
| adding TabPFN-Rel's columns to the hand-built ones       |            -0.0000 |   -0.0010 |    +0.0011 |
| TabPFN-Rel against GraphSAGE                             |            +0.0456 |   +0.0425 |    +0.0484 |

### adoption

Will a new crate be picked up by another maintainer within a year? 47,469 test crates.

| features                         | model                        |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:---------------------------------|:-----------------------------|--------:|-------:|--------:|---------:|---------:|
| none                             | base rate / median           |  0.5000 | 0.0527 |  0.0600 |   0.0320 |          |
| the crate's earlier labels       | their mean                   |  0.5000 | 0.0527 |  0.0600 |   0.0320 |          |
| one column, picked on validation | its rank                     |  0.7378 | 0.1748 |  0.4300 |   0.2640 |          |
| the graph itself                 | GraphSAGE (RelArena default) |  0.8123 | 0.3524 |  0.9300 |   0.6060 |          |
| hand-built SQL                   | LightGBM, tuned              |  0.8730 | 0.4373 |  0.9500 |   0.6630 |          |
| TabPFN-Rel's, plain schema       | LightGBM, tuned              |  0.8461 | 0.3868 |  0.9400 |   0.6140 |          |
| TabPFN-Rel's, unrolled schema    | LightGBM, tuned              |  0.8508 | 0.3862 |  0.9200 |   0.6150 |          |
| TabPFN-Rel's, plain schema       | TabPFN-Rel                   |  0.8639 | 0.4106 |  0.9400 |   0.6360 |  197,625 |
| TabPFN-Rel's, unrolled schema    | TabPFN-Rel                   |  0.8715 | 0.4188 |  0.9500 |   0.6430 |  243,134 |
| hand-built SQL                   | TabPFN-4                     |  0.8819 | 0.4417 |  0.9400 |   0.6580 |  141,409 |

Paired bootstrap over the test crates, 2,000 resamples:

| comparison                                               |   auroc difference |   95% low |   95% high |
|:---------------------------------------------------------|-------------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |            +0.0076 |   +0.0054 |    +0.0098 |
| unrolled schema against plain schema (LightGBM)          |            +0.0047 |   +0.0014 |    +0.0080 |
| TabPFN-Rel against hand-built SQL + LightGBM             |            -0.0015 |   -0.0057 |    +0.0026 |
| TabPFN-4 against LightGBM, same synthesised columns      |            +0.0208 |   +0.0171 |    +0.0242 |
| TabPFN-4 against LightGBM, same hand-built columns       |            +0.0089 |   +0.0059 |    +0.0117 |
| synthesised against hand-built columns, both in TabPFN-4 |            -0.0104 |   -0.0139 |    -0.0068 |
| adding TabPFN-Rel's columns to the hand-built ones       |            +0.0017 |   -0.0003 |    +0.0038 |
| TabPFN-Rel against GraphSAGE                             |            +0.0592 |   +0.0524 |    +0.0659 |

### growth

How many new outside dependents will an established crate gain in a year? 5,009 test crates.

| features                      | model                           |      mae |   spearman |   mae_log |   tokens |
|:------------------------------|:--------------------------------|---------:|-----------:|----------:|---------:|
| none                          | base rate / median              | 262.0415 |   nan      |    1.6463 |          |
| the crate's earlier labels    | their mean                      | 235.0054 |     0.7427 |    1.0969 |          |
| one column                    | new dependents in the past year | 201.4184 |     0.8358 |    0.9048 |          |
| the graph itself              | GraphSAGE (RelArena default)    | 244.2143 |     0.8257 |    0.9774 |          |
| hand-built SQL                | LightGBM, tuned                 | 187.3656 |     0.8674 |    0.7932 |          |
| TabPFN-Rel's, plain schema    | LightGBM, tuned                 | 196.4866 |     0.8508 |    0.8312 |          |
| TabPFN-Rel's, unrolled schema | LightGBM, tuned                 | 194.0136 |     0.8660 |    0.8625 |          |
| TabPFN-Rel's, plain schema    | TabPFN-Rel                      | 190.3525 |     0.8709 |    0.8333 |   31,230 |
| TabPFN-Rel's, unrolled schema | TabPFN-Rel                      | 182.1411 |     0.8760 |    0.8095 |   39,729 |
| hand-built SQL                | TabPFN-4                        | 176.9702 |     0.8729 |    0.7923 |   26,928 |

Paired bootstrap over the test crates, 2,000 resamples:

| comparison                                               |   mae difference |   95% low |   95% high |
|:---------------------------------------------------------|-----------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |          -8.2113 |  -11.4314 |    -5.6109 |
| unrolled schema against plain schema (LightGBM)          |          -2.4730 |   -5.8416 |    +0.1019 |
| TabPFN-Rel against hand-built SQL + LightGBM             |          -5.2244 |  -16.0822 |    +3.2026 |
| TabPFN-4 against LightGBM, same synthesised columns      |         -11.8725 |  -20.3085 |    -5.2082 |
| TabPFN-4 against LightGBM, same hand-built columns       |         -10.3954 |  -21.1160 |    -2.0279 |
| synthesised against hand-built columns, both in TabPFN-4 |          +5.1709 |   +3.5960 |    +6.6115 |
| adding TabPFN-Rel's columns to the hand-built ones       |          +3.1969 |   +1.6056 |    +4.4723 |
| TabPFN-Rel against GraphSAGE                             |         -62.0731 |  -81.8692 |   -45.8024 |

![Scores](scores.png)

## Seeds

TabPFN-Rel on both schemas with seeds 0, 1 and 2. The last column scores the average of the seeds' predictions; in the difference row, lowest and highest are the 95% interval.

| task     | schema               |   seeds |   mean auroc |   lowest |   highest |   averaged predictions |
|:---------|:---------------------|--------:|-------------:|---------:|----------:|-----------------------:|
| lapse    | plain                |       3 |       0.8388 |   0.8387 |    0.8390 |                 0.8394 |
| lapse    | unrolled             |       3 |       0.8421 |   0.8406 |    0.8434 |                 0.8428 |
| lapse    | unrolled minus plain |         |              |   0.0028 |    0.0041 |                 0.0034 |
| adoption | plain                |       3 |       0.8638 |   0.8628 |    0.8647 |                 0.8644 |
| adoption | unrolled             |       3 |       0.8713 |   0.8711 |    0.8715 |                 0.8719 |
| adoption | unrolled minus plain |         |              |   0.0054 |    0.0096 |                 0.0075 |

## Is the gain only the plain schema's key-mode columns?

In the plain schema `deps` has two keys to `crates`, and synthesis adds the most common value of each key per crate: an arbitrary neighbour's id, which also changes from one build to the next. The unrolled schema has no such columns. Dropping them from the plain matrix and sending it to TabPFN-4 with the same settings:

| task     | metric   |    plain |   plain without key modes |   unrolled |
|:---------|:---------|---------:|--------------------------:|-----------:|
| lapse    | auroc    |   0.8390 |                    0.8387 |     0.8424 |
| adoption | auroc    |   0.8639 |                    0.8632 |     0.8715 |
| growth   | mae      | 190.3525 |                  189.7985 |   182.1411 |

| task     | comparison                                            |   difference |   95% low |   95% high |
|:---------|:------------------------------------------------------|-------------:|----------:|-----------:|
| lapse    | TabPFN-4: plain without the key modes, minus plain    |      -0.0003 |   -0.0008 |    +0.0002 |
| lapse    | TabPFN-4: unrolled, minus plain without the key modes |      +0.0037 |   +0.0029 |    +0.0045 |
| lapse    | LightGBM: plain without the key modes, minus plain    |      -0.0000 |   -0.0010 |    +0.0009 |
| lapse    | LightGBM: unrolled, minus plain without the key modes |      +0.0071 |   +0.0058 |    +0.0083 |
| adoption | TabPFN-4: plain without the key modes, minus plain    |      -0.0007 |   -0.0023 |    +0.0007 |
| adoption | TabPFN-4: unrolled, minus plain without the key modes |      +0.0083 |   +0.0059 |    +0.0108 |
| adoption | LightGBM: plain without the key modes, minus plain    |      +0.0012 |   -0.0019 |    +0.0042 |
| adoption | LightGBM: unrolled, minus plain without the key modes |      +0.0035 |   +0.0005 |    +0.0067 |
| growth   | TabPFN-4: plain without the key modes, minus plain    |      -0.5540 |   -1.5137 |    +0.2782 |
| growth   | TabPFN-4: unrolled, minus plain without the key modes |      -7.6574 |  -10.2103 |    -5.4839 |
| growth   | LightGBM: plain without the key modes, minus plain    |      -0.9546 |   -3.4475 |    +1.0683 |
| growth   | LightGBM: unrolled, minus plain without the key modes |      -1.5184 |   -3.1412 |    -0.1696 |

## Calibration (lapse, TabPFN-Rel, unrolled schema)

| predicted probability   |   crates |   predicted |   observed |
|:------------------------|---------:|------------:|-----------:|
| (-0.001, 0.1]           |    8,558 |       0.037 |      0.046 |
| (0.1, 0.2]              |    3,803 |       0.149 |      0.179 |
| (0.2, 0.3]              |    3,190 |       0.249 |      0.295 |
| (0.3, 0.4]              |    3,148 |       0.350 |      0.346 |
| (0.4, 0.5]              |    3,041 |       0.450 |      0.440 |
| (0.5, 0.6]              |    3,231 |       0.551 |      0.528 |
| (0.6, 0.7]              |    3,307 |       0.651 |      0.637 |
| (0.7, 0.8]              |    3,434 |       0.751 |      0.743 |
| (0.8, 0.9]              |    3,305 |       0.848 |      0.795 |
| (0.9, 1.0]              |    2,041 |       0.935 |      0.939 |

## What the synthesised features miss (lapse)

All rows are TabPFN-4 with the same backend settings; only the columns change.

| run                                                      |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:---------------------------------------------------------|--------:|-------:|--------:|---------:|---------:|
| TabPFN-Rel's features from the crate's own versions only |  0.8307 | 0.7578 |  0.9800 |   0.9250 |   72,160 |
| TabPFN-Rel, plain schema                                 |  0.8390 | 0.7767 |  0.9600 |   0.9570 |  123,997 |
| TabPFN-Rel, unrolled schema                              |  0.8424 | 0.7801 |  0.9700 |   0.9630 |  156,964 |
| unrolled schema + 16 hand-built window counts            |  0.8439 | 0.7835 |  0.9800 |   0.9670 |  160,065 |
| hand-built SQL features alone                            |  0.8477 | 0.7875 |  0.9900 |   0.9670 |   81,661 |
| unrolled schema + all hand-built features                |  0.8477 | 0.7896 |  0.9800 |   0.9650 |  181,771 |

The same union on adoption:

| run                                       |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:------------------------------------------|--------:|-------:|--------:|---------:|---------:|
| TabPFN-Rel, unrolled schema               |  0.8715 | 0.4188 |  0.9500 |   0.6430 |  243,134 |
| hand-built SQL features alone             |  0.8819 | 0.4417 |  0.9400 |   0.6580 |  141,409 |
| unrolled schema + all hand-built features |  0.8836 | 0.4433 |  0.9500 |   0.6650 |  277,879 |

The same union on growth:

| run                                       |      mae |   spearman |   mae_log |   tokens |
|:------------------------------------------|---------:|-----------:|----------:|---------:|
| TabPFN-Rel, unrolled schema               | 182.1411 |     0.8760 |    0.8095 |   39,729 |
| hand-built SQL features alone             | 176.9702 |     0.8729 |    0.7923 |   26,928 |
| unrolled schema + all hand-built features | 180.1671 |     0.8766 |    0.8113 |   46,401 |

## A year earlier (cut on 2024-12-14, scored on 2025)

The same three tasks with every date moved back a year, so the test year is not 2026.

### lapse

28,471 test crates.

| features                         | model                   |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:---------------------------------|:------------------------|--------:|-------:|--------:|---------:|---------:|
| none                             | base rate / median      |  0.5000 | 0.4319 |  0.2200 |   0.3830 |          |
| the crate's earlier labels       | their mean              |  0.5949 | 0.4970 |  0.7100 |   0.6750 |          |
| one column                       | days since last release |  0.7374 | 0.6545 |  0.8200 |   0.7410 |          |
| one column, picked on validation | its rank                |  0.7374 | 0.6545 |  0.8200 |   0.7410 |          |
| hand-built SQL                   | LightGBM, tuned         |  0.8068 | 0.7467 |  0.9300 |   0.9100 |          |
| TabPFN-Rel's, plain schema       | LightGBM, tuned         |  0.7939 | 0.7336 |  0.9000 |   0.8830 |          |
| TabPFN-Rel's, unrolled schema    | LightGBM, tuned         |  0.7963 | 0.7380 |  0.9100 |   0.9090 |          |
| TabPFN-Rel's, plain schema       | TabPFN-Rel              |  0.7930 | 0.7360 |  0.9700 |   0.9100 |   86,434 |
| TabPFN-Rel's, unrolled schema    | TabPFN-Rel              |  0.7938 | 0.7365 |  0.9700 |   0.9230 |  111,207 |
| hand-built SQL                   | TabPFN-4                |  0.8086 | 0.7493 |  0.9800 |   0.8960 |   54,672 |

| comparison                                               |   auroc difference |   95% low |   95% high |
|:---------------------------------------------------------|-------------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |            +0.0008 |   -0.0001 |    +0.0017 |
| unrolled schema against plain schema (LightGBM)          |            +0.0024 |   +0.0011 |    +0.0037 |
| TabPFN-Rel against hand-built SQL + LightGBM             |            -0.0130 |   -0.0154 |    -0.0106 |
| TabPFN-4 against LightGBM, same synthesised columns      |            -0.0024 |   -0.0045 |    -0.0004 |
| TabPFN-4 against LightGBM, same hand-built columns       |            +0.0018 |   +0.0001 |    +0.0035 |
| synthesised against hand-built columns, both in TabPFN-4 |            -0.0148 |   -0.0168 |    -0.0128 |

### adoption

35,254 test crates.

| features                         | model              |   auroc |     ap |   p@100 |   p@1000 |   tokens |
|:---------------------------------|:-------------------|--------:|-------:|--------:|---------:|---------:|
| none                             | base rate / median |  0.5000 | 0.0462 |  0.0300 |   0.0540 |          |
| the crate's earlier labels       | their mean         |  0.5000 | 0.0462 |  0.0300 |   0.0540 |          |
| one column, picked on validation | its rank           |  0.7554 | 0.1471 |  0.1200 |   0.2520 |          |
| hand-built SQL                   | LightGBM, tuned    |  0.8800 | 0.4487 |  0.9500 |   0.5790 |          |
| TabPFN-Rel's, plain schema       | LightGBM, tuned    |  0.8503 | 0.3850 |  0.9200 |   0.5190 |          |
| TabPFN-Rel's, unrolled schema    | LightGBM, tuned    |  0.8614 | 0.4115 |  0.9100 |   0.5450 |          |
| TabPFN-Rel's, plain schema       | TabPFN-Rel         |  0.8709 | 0.4168 |  0.9400 |   0.5440 |  138,775 |
| TabPFN-Rel's, unrolled schema    | TabPFN-Rel         |  0.8773 | 0.4373 |  0.9600 |   0.5600 |  173,802 |
| hand-built SQL                   | TabPFN-4           |  0.8933 | 0.4687 |  0.9300 |   0.5860 |   95,576 |

| comparison                                               |   auroc difference |   95% low |   95% high |
|:---------------------------------------------------------|-------------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |            +0.0064 |   +0.0037 |    +0.0093 |
| unrolled schema against plain schema (LightGBM)          |            +0.0110 |   +0.0067 |    +0.0150 |
| TabPFN-Rel against hand-built SQL + LightGBM             |            -0.0027 |   -0.0072 |    +0.0018 |
| TabPFN-4 against LightGBM, same synthesised columns      |            +0.0159 |   +0.0119 |    +0.0200 |
| TabPFN-4 against LightGBM, same hand-built columns       |            +0.0133 |   +0.0097 |    +0.0169 |
| synthesised against hand-built columns, both in TabPFN-4 |            -0.0160 |   -0.0198 |    -0.0123 |

### growth

4,052 test crates.

| features                      | model                           |     mae |   spearman |   mae_log |   tokens |
|:------------------------------|:--------------------------------|--------:|-----------:|----------:|---------:|
| none                          | base rate / median              | 78.3460 |   nan      |    1.3424 |          |
| the crate's earlier labels    | their mean                      | 53.1462 |     0.7677 |    0.7393 |          |
| one column                    | new dependents in the past year | 33.2717 |     0.8691 |    0.5378 |          |
| hand-built SQL                | LightGBM, tuned                 | 31.6022 |     0.8888 |    0.4966 |          |
| TabPFN-Rel's, plain schema    | LightGBM, tuned                 | 33.4444 |     0.8829 |    0.5147 |          |
| TabPFN-Rel's, unrolled schema | LightGBM, tuned                 | 32.5235 |     0.8868 |    0.5060 |          |
| TabPFN-Rel's, plain schema    | TabPFN-Rel                      | 26.7615 |     0.8912 |    0.4878 |   26,144 |
| TabPFN-Rel's, unrolled schema | TabPFN-Rel                      | 26.2316 |     0.8938 |    0.4821 |   32,478 |
| hand-built SQL                | TabPFN-4                        | 26.1180 |     0.8885 |    0.4938 |   26,422 |

| comparison                                               |   mae difference |   95% low |   95% high |
|:---------------------------------------------------------|-----------------:|----------:|-----------:|
| unrolled schema against plain schema (TabPFN-Rel)        |          -0.5299 |   -1.3399 |    +0.1640 |
| unrolled schema against plain schema (LightGBM)          |          -0.9209 |   -1.6938 |    -0.1649 |
| TabPFN-Rel against hand-built SQL + LightGBM             |          -5.3706 |  -10.3455 |    -1.5970 |
| TabPFN-4 against LightGBM, same synthesised columns      |          -6.2918 |  -10.9606 |    -2.7941 |
| TabPFN-4 against LightGBM, same hand-built columns       |          -5.4843 |  -10.1546 |    -1.9827 |
| synthesised against hand-built columns, both in TabPFN-4 |          +0.1137 |   -0.5449 |    +0.6923 |

## Forecast: the year after the dump

TabPFN-Rel (unrolled schema) fitted on every labelled year and applied to the 146,045 crates that had a release in the year before the dump and have at least one dependent. It expects 61,399 of them (42%) to publish nothing in the following 365 days. The full list is `results/forecast.csv`; it can be scored against a dump taken a year later.

| dependents now   |   crates |   expected to go quiet |   probability over 0.5 |
|:-----------------|---------:|-----------------------:|-----------------------:|
| 1                |   64,981 |                 31,162 |                 31,860 |
| 2 to 9           |   68,861 |                 27,166 |                 26,376 |
| 10 to 99         |   10,879 |                  2,892 |                  2,452 |
| 100 to 999       |    1,071 |                    155 |                     81 |
| 1,000 or more    |      253 |                     23 |                      5 |

Crates with 300 or more dependents and a probability over 0.5. No release is not the same as abandoned: several of these are small, finished crates.

| name                        |   dependents |   days_since_release |   p_no_release |
|:----------------------------|-------------:|---------------------:|---------------:|
| eyre                        |         1744 |                  134 |          0.506 |
| num-derive                  |         1525 |                  155 |          0.607 |
| cortex-m-rt                 |         1147 |                   90 |          0.602 |
| httpdate                    |         1098 |                    9 |          0.537 |
| pretty_env_logger           |         1003 |                   30 |          0.773 |
| shlex                       |          937 |                  220 |          0.513 |
| num-integer                 |          916 |                  133 |          0.567 |
| critical-section            |          884 |                  197 |          0.548 |
| async-recursion             |          829 |                   81 |          0.631 |
| futures-timer               |          695 |                  217 |          0.642 |
| googleapis-tonic-google-api |          528 |                  186 |          0.736 |
| tree-sitter-c-sharp         |          469 |                    7 |          0.704 |
| cortexa-aws-errors          |          449 |                   20 |          0.615 |
| cortexa-aws-core            |          448 |                   20 |          0.575 |
| cortexa-aws-protocols       |          446 |                   20 |          0.530 |
| nanoid                      |          391 |                  254 |          0.790 |
| cfg_aliases                 |          383 |                  160 |          0.697 |
| ark-std                     |          354 |                  241 |          0.595 |
| displaydoc                  |          346 |                  148 |          0.705 |
| googleapis-tonic-google-rpc |          319 |                  186 |          0.696 |
| google-clis-common          |          306 |                  356 |          0.774 |
| base32                      |          305 |                    3 |          0.607 |

## Tokens

5,165,025 TabPFN tokens across 37 API runs, read from the account counter before and after each run (every run is listed in `results/runs.csv`).

`lapse/dfs-plain+tabpfn4` read 443,997 against an estimate of 114,235. Every other run came in at 1.05 to 1.25 times its estimate, so that reading most likely includes other use of the same account in the same minute.
