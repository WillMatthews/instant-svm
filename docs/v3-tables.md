# V3 score tables

The development selection was **scratch**. See the [protocol and interpretation](v3-experiments.md) and [full results](../results/v3_eval.json).

## Per-task ranking

Entries are mean AUC. The cross-encoder requires each prompt and passage together at inference. The other rows compile a single linear classifier.

| Model | Dev | Unseen genres | Challenge | Commons | OpenAssistant | OOD-40 | OOD-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 | 0.747 | 0.756 | 0.783 | 0.718 | 0.786 | 0.857 | 0.965 |
| control | 0.890 | 0.898 | 0.794 | 0.831 | 0.872 | 0.886 | 0.958 |
| quarter | 0.889 | 0.896 | 0.795 | 0.832 | 0.861 | 0.887 | 0.956 |
| mixed | 0.879 | 0.885 | 0.812 | 0.810 | 0.842 | 0.893 | 0.965 |
| scratch | 0.914 | 0.923 | 0.784 | 0.852 | 0.867 | 0.854 | 0.914 |
| long | 0.908 | 0.917 | 0.798 | 0.853 | 0.881 | 0.886 | 0.956 |
| control17 | 0.890 | 0.897 | 0.797 | 0.832 | 0.864 | 0.887 | 0.958 |
| control91 | 0.890 | 0.898 | 0.793 | 0.835 | 0.868 | 0.885 | 0.957 |
| teacher | 0.889 | 0.897 | 0.803 | 0.826 | 0.864 | 0.887 | 0.953 |
| light | 0.890 | 0.898 | 0.796 | 0.829 | 0.871 | 0.888 | 0.958 |
| soft | 0.892 | 0.900 | 0.795 | 0.833 | 0.873 | 0.886 | 0.958 |
| filtered | 0.889 | 0.897 | 0.804 | 0.826 | 0.864 | 0.887 | 0.953 |
| teacher17 | 0.889 | 0.896 | 0.804 | 0.823 | 0.857 | 0.887 | 0.952 |
| teacher91 | 0.889 | 0.897 | 0.805 | 0.830 | 0.861 | 0.885 | 0.950 |
| coverage | 0.905 | 0.913 | 0.795 | 0.846 | 0.876 | 0.885 | 0.957 |
| coverage_teacher | 0.902 | 0.910 | 0.801 | 0.840 | 0.867 | 0.885 | 0.949 |
| scratch_teacher | 0.902 | 0.911 | 0.774 | 0.830 | 0.829 | 0.839 | 0.909 |
| teacher_blend | 0.881 | 0.887 | 0.811 | 0.818 | 0.850 | 0.889 | 0.961 |
| control_blend | 0.880 | 0.886 | 0.803 | 0.823 | 0.857 | 0.890 | 0.965 |
| long_blend | 0.899 | 0.906 | 0.805 | 0.841 | 0.869 | 0.891 | 0.965 |
| large | 0.914 | 0.921 | 0.790 | 0.793 | 0.777 | 0.856 | 0.934 |
| cross | — | 0.966 | 0.822 | 0.928 | 0.825 | 0.882 | 0.930 |

## Paired ranking differences

Positive values favour the first model. Intervals resample task families and use seed 42 for training. They exclude variation due to model selection and training seeds.

### scratch versus v2

| Evaluation | Groups | AUC difference | 95% low | 95% high |
|---|---:|---:|---:|---:|
| Unseen genres | 1170 | 0.167 | 0.163 | 0.171 |
| Challenge | 60 | 0.001 | -0.040 | 0.047 |
| Commons | 10 | 0.134 | 0.092 | 0.170 |
| OpenAssistant | 6 | 0.081 | 0.043 | 0.127 |
| OOD-40 | 40 | -0.003 | -0.040 | 0.038 |
| OOD-5 | 5 | -0.052 | -0.089 | -0.007 |

### teacher versus control

| Evaluation | Groups | AUC difference | 95% low | 95% high |
|---|---:|---:|---:|---:|
| Unseen genres | 1170 | -0.001 | -0.002 | -0.001 |
| Challenge | 60 | 0.009 | -0.000 | 0.019 |
| Commons | 10 | -0.005 | -0.011 | -0.000 |
| OpenAssistant | 6 | -0.008 | -0.015 | -0.001 |
| OOD-40 | 40 | 0.001 | -0.004 | 0.006 |
| OOD-5 | 5 | -0.005 | -0.010 | 0.001 |

### coverage_teacher versus coverage

| Evaluation | Groups | AUC difference | 95% low | 95% high |
|---|---:|---:|---:|---:|
| Unseen genres | 1170 | -0.003 | -0.003 | -0.002 |
| Challenge | 60 | 0.006 | -0.003 | 0.016 |
| Commons | 10 | -0.007 | -0.011 | -0.002 |
| OpenAssistant | 6 | -0.010 | -0.016 | -0.003 |
| OOD-40 | 40 | -0.000 | -0.004 | 0.003 |
| OOD-5 | 5 | -0.008 | -0.017 | 0.000 |

### scratch_teacher versus scratch

| Evaluation | Groups | AUC difference | 95% low | 95% high |
|---|---:|---:|---:|---:|
| Unseen genres | 1170 | -0.011 | -0.012 | -0.010 |
| Challenge | 60 | -0.010 | -0.026 | 0.006 |
| Commons | 10 | -0.021 | -0.029 | -0.014 |
| OpenAssistant | 6 | -0.038 | -0.051 | -0.026 |
| OOD-40 | 40 | -0.016 | -0.031 | -0.001 |
| OOD-5 | 5 | -0.005 | -0.017 | 0.008 |

## Training seed variation

Each difference compares distillation against ordinary fine-tuning with the same seed. The data split and teacher are fixed.

| Evaluation | Seed 42 | Seed 17 | Seed 91 | Mean |
|---|---:|---:|---:|---:|
| Unseen genres | -0.001 | -0.001 | -0.002 | -0.001 |
| Challenge | 0.009 | 0.006 | 0.012 | 0.009 |
| Commons | -0.005 | -0.009 | -0.005 | -0.006 |
| OpenAssistant | -0.008 | -0.007 | -0.007 | -0.007 |
| OOD-40 | 0.001 | 0.000 | 0.000 | 0.001 |
| OOD-5 | -0.005 | -0.007 | -0.006 | -0.006 |

## v2

### Canonical decisions and alternate wordings

| Evaluation | AUC | F1 | Precision | Recall | Hard-negative accuracy | Rephrased AUC | Rephrased F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.756 | 0.535 | 0.548 | 0.672 | 0.622 | — | — |
| Challenge | 0.783 | 0.761 | 0.656 | 0.919 | 0.292 | 0.815 | 0.762 |
| Commons | 0.718 | 0.578 | 0.561 | 0.691 | 0.561 | 0.665 | 0.439 |
| OpenAssistant | 0.786 | 0.538 | 0.425 | 0.802 | 0.580 | 0.813 | 0.541 |
| OOD-40 | 0.857 | 0.745 | 0.741 | 0.796 | 0.637 | 0.831 | 0.696 |
| OOD-5 | 0.965 | 0.896 | 0.881 | 0.915 | 0.824 | 0.950 | 0.840 |

### Threshold calibration

The development-selected fraction is 0.000 for global, 1.000 for learned. Shifting the intercept preserves AUC.

| Evaluation | Original F1 | Global F1 | Learned F1 | Original HN | Global HN | Learned HN |
|---|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.535 | 0.535 | 0.577 | 0.622 | 0.622 | 0.656 |
| Challenge | 0.761 | 0.761 | 0.741 | 0.292 | 0.292 | 0.371 |
| Commons | 0.578 | 0.578 | 0.620 | 0.561 | 0.561 | 0.318 |
| OpenAssistant | 0.538 | 0.538 | 0.501 | 0.580 | 0.580 | 0.521 |
| OOD-40 | 0.745 | 0.745 | 0.758 | 0.637 | 0.637 | 0.593 |
| OOD-5 | 0.896 | 0.896 | 0.895 | 0.824 | 0.824 | 0.808 |

### Probability calibration

| Evaluation | Raw Brier | Platt Brier | Raw log loss | Platt log loss | Raw ECE | Platt ECE |
|---|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.236 | 0.222 | 0.674 | 0.634 | 0.106 | 0.013 |
| Challenge | 0.199 | 0.191 | 0.593 | 0.565 | 0.119 | 0.072 |
| Commons | 0.220 | 0.219 | 0.630 | 0.628 | 0.075 | 0.055 |
| OpenAssistant | 0.224 | 0.188 | 0.636 | 0.563 | 0.258 | 0.190 |
| OOD-40 | 0.163 | 0.176 | 0.489 | 0.525 | 0.041 | 0.115 |
| OOD-5 | 0.093 | 0.129 | 0.322 | 0.429 | 0.133 | 0.215 |

### Known logical structure

The composed version receives the component prompts and operator explicitly. It reverses the margin for an inverse and uses the minimum for conjunction or maximum for disjunction. Exclusion takes the minimum of one margin and the opposite of the other. Binary operations require two planes.

| Set and rule | Direct AUC | Composed AUC | Direct F1 | Composed F1 |
|---|---:|---:|---:|---:|
| Unseen genres inverse | 0.573 | 0.872 | 0.277 | 0.662 |
| Unseen genres both | 0.813 | 0.825 | 0.498 | 0.484 |
| Unseen genres either | 0.848 | 0.841 | 0.828 | 0.843 |
| Unseen genres exclusion | 0.747 | 0.831 | 0.478 | 0.464 |
| Commons inverse | 0.525 | 0.789 | 0.490 | 0.709 |
| Commons both | 0.762 | 0.741 | 0.498 | 0.474 |
| Commons either | 0.840 | 0.748 | 0.841 | 0.781 |
| Commons exclusion | 0.756 | 0.819 | 0.474 | 0.498 |

### Storage precision of compiled weights

| Evaluation | Decisions | FP16 flips | Int8 flips | FP16 AUC | Int8 AUC |
|---|---:|---:|---:|---:|---:|
| Unseen genres | 216256 | 4 | 328 | 0.756 | 0.756 |
| Challenge | 720 | 0 | 1 | 0.783 | 0.783 |
| Commons | 3200 | 0 | 7 | 0.718 | 0.718 |
| OpenAssistant | 768 | 0 | 1 | 0.786 | 0.786 |
| OOD-40 | 1795 | 0 | 3 | 0.857 | 0.857 |
| OOD-5 | 450 | 0 | 1 | 0.965 | 0.965 |

## scratch

### Canonical decisions and alternate wordings

| Evaluation | AUC | F1 | Precision | Recall | Hard-negative accuracy | Rephrased AUC | Rephrased F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.923 | 0.771 | 0.771 | 0.837 | 0.810 | — | — |
| Challenge | 0.784 | 0.739 | 0.673 | 0.867 | 0.350 | 0.776 | 0.733 |
| Commons | 0.852 | 0.732 | 0.669 | 0.874 | 0.562 | 0.835 | 0.671 |
| OpenAssistant | 0.867 | 0.525 | 0.381 | 0.953 | 0.344 | 0.857 | 0.538 |
| OOD-40 | 0.854 | 0.745 | 0.694 | 0.846 | 0.528 | 0.807 | 0.662 |
| OOD-5 | 0.914 | 0.788 | 0.702 | 0.920 | 0.424 | 0.919 | 0.760 |

### Threshold calibration

The development-selected fraction is 0.000 for global, 0.000 for learned. Shifting the intercept preserves AUC.

| Evaluation | Original F1 | Global F1 | Learned F1 | Original HN | Global HN | Learned HN |
|---|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.771 | 0.771 | 0.771 | 0.810 | 0.810 | 0.810 |
| Challenge | 0.739 | 0.739 | 0.739 | 0.350 | 0.350 | 0.350 |
| Commons | 0.732 | 0.732 | 0.732 | 0.562 | 0.562 | 0.562 |
| OpenAssistant | 0.525 | 0.525 | 0.525 | 0.344 | 0.344 | 0.344 |
| OOD-40 | 0.745 | 0.745 | 0.745 | 0.528 | 0.528 | 0.528 |
| OOD-5 | 0.788 | 0.788 | 0.788 | 0.424 | 0.424 | 0.424 |

### Probability calibration

| Evaluation | Raw Brier | Platt Brier | Raw log loss | Platt log loss | Raw ECE | Platt ECE |
|---|---:|---:|---:|---:|---:|---:|
| Unseen genres | 0.141 | 0.124 | 0.446 | 0.387 | 0.118 | 0.003 |
| Challenge | 0.201 | 0.213 | 0.593 | 0.692 | 0.081 | 0.120 |
| Commons | 0.181 | 0.170 | 0.541 | 0.511 | 0.114 | 0.074 |
| OpenAssistant | 0.263 | 0.266 | 0.721 | 0.757 | 0.338 | 0.332 |
| OOD-40 | 0.176 | 0.174 | 0.529 | 0.531 | 0.082 | 0.067 |
| OOD-5 | 0.151 | 0.152 | 0.463 | 0.491 | 0.111 | 0.097 |

### Known logical structure

The composed version receives the component prompts and operator explicitly. It reverses the margin for an inverse and uses the minimum for conjunction or maximum for disjunction. Exclusion takes the minimum of one margin and the opposite of the other. Binary operations require two planes.

| Set and rule | Direct AUC | Composed AUC | Direct F1 | Composed F1 |
|---|---:|---:|---:|---:|
| Unseen genres inverse | 0.900 | 0.950 | 0.780 | 0.846 |
| Unseen genres both | 0.915 | 0.937 | 0.671 | 0.711 |
| Unseen genres either | 0.949 | 0.953 | 0.897 | 0.924 |
| Unseen genres exclusion | 0.908 | 0.929 | 0.661 | 0.695 |
| Commons inverse | 0.693 | 0.947 | 0.689 | 0.643 |
| Commons both | 0.880 | 0.913 | 0.639 | 0.668 |
| Commons either | 0.915 | 0.927 | 0.880 | 0.897 |
| Commons exclusion | 0.869 | 0.888 | 0.657 | 0.490 |

### Storage precision of compiled weights

| Evaluation | Decisions | FP16 flips | Int8 flips | FP16 AUC | Int8 AUC |
|---|---:|---:|---:|---:|---:|
| Unseen genres | 216256 | 9 | 309 | 0.923 | 0.923 |
| Challenge | 720 | 0 | 2 | 0.784 | 0.784 |
| Commons | 3200 | 0 | 2 | 0.852 | 0.852 |
| OpenAssistant | 768 | 0 | 0 | 0.867 | 0.867 |
| OOD-40 | 1795 | 0 | 1 | 0.854 | 0.854 |
| OOD-5 | 450 | 0 | 0 | 0.914 | 0.914 |

## Breakdown by held-out genre

| Genre | Rules | v2 AUC | Candidate AUC | v2 F1 | Candidate F1 |
|---|---:|---:|---:|---:|---:|
| achievement descriptions | 208 | 0.704 | 0.901 | 0.523 | 0.736 |
| assignment instructions | 560 | 0.773 | 0.948 | 0.545 | 0.810 |
| audit findings | 200 | 0.710 | 0.902 | 0.444 | 0.747 |
| conference poster summaries | 200 | 0.723 | 0.928 | 0.484 | 0.758 |
| contract clauses | 600 | 0.805 | 0.952 | 0.586 | 0.820 |
| editorial decision letters | 120 | 0.793 | 0.904 | 0.507 | 0.697 |
| fairy tales | 240 | 0.695 | 0.892 | 0.489 | 0.733 |
| family group texts | 208 | 0.796 | 0.935 | 0.593 | 0.789 |
| forum replies | 576 | 0.801 | 0.953 | 0.609 | 0.833 |
| game item tooltips | 192 | 0.731 | 0.923 | 0.519 | 0.761 |
| gardening almanac entries | 168 | 0.699 | 0.910 | 0.551 | 0.763 |
| historical fiction dialogue | 248 | 0.699 | 0.885 | 0.529 | 0.728 |
| image metadata tags | 160 | 0.736 | 0.921 | 0.550 | 0.764 |
| key-value telemetry readings | 208 | 0.669 | 0.850 | 0.481 | 0.682 |
| meeting interruptions | 200 | 0.728 | 0.870 | 0.530 | 0.707 |
| newspaper headlines | 600 | 0.810 | 0.953 | 0.543 | 0.830 |
| payment receipts | 192 | 0.683 | 0.819 | 0.469 | 0.571 |
| personal classified ads | 152 | 0.710 | 0.889 | 0.546 | 0.731 |
| podcast descriptions | 608 | 0.790 | 0.951 | 0.549 | 0.819 |
| printer display messages | 112 | 0.751 | 0.919 | 0.526 | 0.756 |
| procurement bid abstracts | 208 | 0.697 | 0.865 | 0.497 | 0.676 |
| public consultation responses | 184 | 0.767 | 0.921 | 0.545 | 0.743 |
| recipes | 560 | 0.720 | 0.931 | 0.492 | 0.783 |
| records retention schedules | 208 | 0.728 | 0.870 | 0.538 | 0.704 |
| screenplay scenes | 200 | 0.638 | 0.838 | 0.480 | 0.606 |
| short news briefs | 568 | 0.802 | 0.959 | 0.545 | 0.831 |
| software localisation strings | 232 | 0.748 | 0.915 | 0.566 | 0.769 |
| sports commentary | 584 | 0.796 | 0.950 | 0.558 | 0.807 |
| spreadsheet cell annotations | 248 | 0.754 | 0.919 | 0.505 | 0.773 |
| structured calendar entries | 248 | 0.742 | 0.925 | 0.558 | 0.740 |
| unit test names and assertions | 152 | 0.724 | 0.879 | 0.418 | 0.710 |
| zoning appeal statements | 216 | 0.782 | 0.920 | 0.534 | 0.749 |
