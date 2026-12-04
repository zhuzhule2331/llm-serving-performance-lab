# Multi-GPU latency / 多卡推理延迟

Dual RTX 3090 in WSL2, no usable P2P; NCCL SHM. Qwen3-VL-8B-Instruct, fixed 32 output tokens; temperature 0, ignore_eos. R6 uses 32 requests per condition; R7 saturation uses two waves of 128 requests (reused pool). Nearest-rank per protocol; P95 is descriptive. TTFT/TPOT are SSE-client metrics, not direct GPU kernel time.

## R6 same-G16 TP2 BF16 → rank-local W8 (20 conditions)

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text C1 | 83.71 → 94.63 | 136.45 → 107.89 | 19.45 → 12.53 | 20.58 → 13.36 | 698.63 → 493.44 | 748.42 → 515.40 | 46.32 → 68.01 |
| text C2 | 144.88 → 141.45 | 204.25 → 194.84 | 19.78 → 14.45 | 21.96 → 16.44 | 747.15 → 588.44 | 831.90 → 632.49 | 85.51 → 110.65 |
| text C4 | 238.85 → 196.47 | 287.23 → 251.08 | 19.73 → 14.33 | 24.07 → 17.72 | 855.31 → 636.59 | 919.77 → 684.35 | 150.72 → 198.11 |
| text C8 | 424.35 → 373.83 | 507.28 → 422.83 | 22.30 → 14.47 | 31.63 → 23.41 | 1117.85 → 829.92 | 1147.88 → 877.11 | 230.20 → 302.62 |
| text C16 | 621.85 → 586.45 | 904.64 → 795.17 | 30.03 → 22.04 | 45.06 → 35.72 | 1549.41 → 1271.12 | 1591.30 → 1338.06 | 322.91 → 393.55 |
| long C1 | 318.97 → 284.18 | 550.54 → 477.02 | 20.96 → 12.99 | 22.06 → 13.96 | 962.31 → 691.32 | 1233.84 → 902.38 | 32.72 → 46.05 |
| long C2 | 483.40 → 431.28 | 747.57 → 678.93 | 26.92 → 15.37 | 38.38 → 28.68 | 1302.72 → 974.60 | 1755.67 → 1333.13 | 48.84 → 64.58 |
| long C4 | 701.75 → 580.31 | 1152.83 → 983.77 | 41.08 → 28.89 | 68.26 → 54.37 | 1785.32 → 1401.50 | 2690.87 → 2159.95 | 66.03 → 85.77 |
| long C8 | 1470.79 → 1244.42 | 2479.66 → 2005.74 | 57.68 → 37.56 | 99.55 → 78.35 | 3383.23 → 2535.13 | 3944.89 → 3099.85 | 77.34 → 99.11 |
| long C16 | 2741.61 → 2533.51 | 5545.73 → 4742.67 | 98.79 → 73.42 | 172.57 → 143.54 | 5907.98 → 4828.73 | 6446.76 → 5363.37 | 84.80 → 104.50 |
| image C1 | 245.83 → 238.14 | 400.87 → 407.43 | 19.38 → 12.65 | 20.68 → 13.73 | 868.19 → 661.40 | 1015.00 → 790.51 | 36.12 → 48.56 |
| image C2 | 334.66 → 320.50 | 566.24 → 531.38 | 21.55 → 13.32 | 27.86 → 19.34 | 1063.97 → 846.21 | 1431.62 → 994.93 | 58.70 → 76.09 |
| image C4 | 869.57 → 727.64 | 998.80 → 999.66 | 21.82 → 15.32 | 41.97 → 32.74 | 1560.52 → 1252.79 | 1675.35 → 1430.30 | 81.83 → 101.74 |
| image C8 | 1318.91 → 1277.30 | 2052.39 → 1743.47 | 34.73 → 26.35 | 61.50 → 58.96 | 2296.64 → 2077.46 | 2738.08 → 2293.85 | 107.41 → 122.49 |
| image C16 | 2261.44 → 2434.54 | 3547.82 → 4474.56 | 59.78 → 57.34 | 111.64 → 108.75 | 4056.66 → 4352.20 | 4312.18 → 5130.41 | 124.43 → 119.67 |
| mixed C1 | 237.94 → 226.79 | 469.51 → 418.17 | 19.54 → 13.13 | 20.97 → 14.19 | 854.16 → 636.80 | 1108.53 → 832.51 | 37.72 → 50.71 |
| mixed C2 | 328.32 → 294.49 | 731.83 → 611.23 | 22.45 → 15.80 | 28.68 → 22.23 | 1048.54 → 829.85 | 1430.16 → 1155.08 | 58.96 → 77.05 |
| mixed C4 | 699.77 → 582.84 | 1018.70 → 861.46 | 22.24 → 16.14 | 46.32 → 39.20 | 1421.93 → 1147.42 | 1773.59 → 1412.35 | 87.27 → 108.57 |
| mixed C8 | 1105.83 → 944.03 | 1653.07 → 1465.39 | 29.27 → 20.19 | 64.91 → 54.01 | 2182.16 → 1811.01 | 2462.74 → 2018.11 | 114.72 → 141.90 |
| mixed C16 | 1990.81 → 1610.09 | 3067.41 → 2801.93 | 51.59 → 48.53 | 107.85 → 94.43 | 3778.62 → 3212.84 | 3864.98 → 3379.38 | 133.14 → 156.61 |

Source: [r6 CSV](../data/r6_matrix.csv). BF16 row `TP2_G16`, W8 row `TP2_W8_LOCAL_G16`. Same capture range. R6 evidence was verified against the historical archive in the existing project; this update reads public aggregates only.

## R6 paired gate

18/20 pass. Both waves require ≥1.05× throughput and TTFT/TPOT P95 ratios ≤1.10 with matched inputs. text C2 fails one wave TTFT; image C16 regresses in throughput and TTFT. Do not substitute aggregate ratios for wave gates.

| Workload | C | Throughput ratio | TTFT P95 ratio | TPOT P95 ratio | Min wave speedup | Max wave TTFT ratio | Max wave TPOT ratio | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image | 1 | 1.3445 | 1.0164 | 0.6637 | 1.3341 | 0.9487 | 0.6775 | True |
| image | 2 | 1.2963 | 0.9384 | 0.6943 | 1.2747 | 0.9545 | 0.7292 | True |
| image | 4 | 1.2433 | 1.0009 | 0.7800 | 1.1997 | 1.0012 | 0.7982 | True |
| image | 8 | 1.1404 | 0.8495 | 0.9587 | 1.1378 | 0.9989 | 0.9890 | True |
| image | 16 | 0.9618 | 1.2612 | 0.9741 | 0.8407 | 1.2907 | 1.1157 | False |
| long | 1 | 1.4077 | 0.8665 | 0.6328 | 1.4066 | 0.8748 | 0.6522 | True |
| long | 2 | 1.3223 | 0.9082 | 0.7473 | 1.3110 | 1.0314 | 0.7603 | True |
| long | 4 | 1.2988 | 0.8533 | 0.7964 | 1.2700 | 0.8532 | 0.8037 | True |
| long | 8 | 1.2815 | 0.8089 | 0.7871 | 1.2809 | 0.8166 | 0.7949 | True |
| long | 16 | 1.2322 | 0.8552 | 0.8317 | 1.2008 | 0.8547 | 0.8376 | True |
| mixed | 1 | 1.3442 | 0.8907 | 0.6765 | 1.3348 | 0.9284 | 0.7399 | True |
| mixed | 2 | 1.3069 | 0.8352 | 0.7752 | 1.3050 | 0.8687 | 0.7635 | True |
| mixed | 4 | 1.2442 | 0.8457 | 0.8464 | 1.2434 | 0.8466 | 0.8464 | True |
| mixed | 8 | 1.2369 | 0.8865 | 0.8322 | 1.2106 | 0.9036 | 0.8322 | True |
| mixed | 16 | 1.1763 | 0.9135 | 0.8755 | 1.1436 | 0.9162 | 0.8791 | True |
| text | 1 | 1.4682 | 0.7907 | 0.6492 | 1.4241 | 0.8641 | 0.6547 | True |
| text | 2 | 1.2941 | 0.9539 | 0.7486 | 1.2924 | 1.1269 | 0.7572 | False |
| text | 4 | 1.3144 | 0.8742 | 0.7363 | 1.2883 | 0.8744 | 0.7853 | True |
| text | 8 | 1.3146 | 0.8335 | 0.7399 | 1.3029 | 0.9471 | 0.7456 | True |
| text | 16 | 1.2187 | 0.8790 | 0.7927 | 1.1861 | 0.8990 | 0.8200 | True |

Source: [gate CSV](../data/r6_pure_w8_gate.csv).

## R7 DP2 RR → COST, same G32

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sat_text C16 | 213.76 → 421.52 | 419.67 → 680.81 | 31.48 → 28.71 | 60.49 → 45.91 | 1190.36 → 1317.80 | 2141.64 → 1833.76 | 344.08 → 367.62 |
| sat_text C32 | 489.78 → 669.13 | 966.83 → 1407.56 | 44.95 → 38.70 | 102.11 → 69.12 | 1729.60 → 1890.44 | 3880.24 → 2848.16 | 428.45 → 471.65 |
| sat_text C64 | 1124.87 → 1387.55 | 2560.73 → 2551.94 | 70.01 → 64.61 | 109.09 → 112.98 | 3357.28 → 3353.72 | 5577.22 → 4676.16 | 509.06 → 495.17 |
| sat_text C128 | 2723.02 → 2628.86 | 6322.82 → 6608.94 | 73.58 → 70.83 | 116.42 → 121.32 | 5319.16 → 5621.80 | 8379.97 → 8455.56 | 499.81 → 451.68 |
| sat_long C16 | 543.39 → 1041.68 | 1988.98 → 2401.18 | 69.92 → 65.73 | 199.66 → 110.37 | 3081.05 → 3048.33 | 7089.44 → 4643.95 | 133.56 → 148.45 |
| sat_long C32 | 1402.19 → 1610.04 | 4226.12 → 4165.95 | 112.44 → 128.03 | 399.33 → 206.41 | 6144.37 → 5473.95 | 15077.27 → 9133.62 | 138.79 → 165.10 |
| sat_long C64 | 4857.13 → 2470.33 | 10390.86 → 11096.84 | 245.49 → 267.38 | 416.16 → 398.31 | 12948.45 → 10516.85 | 23276.54 → 23011.91 | 139.03 → 164.47 |
| sat_long C128 | 11816.00 → 11535.35 | 25883.81 → 25390.96 | 300.29 → 296.47 | 413.29 → 414.21 | 20830.69 → 19984.82 | 29169.98 → 28823.08 | 139.00 → 140.62 |
| sat_image C16 | 395.41 → 1104.14 | 1215.31 → 1711.52 | 32.90 → 29.64 | 98.89 → 56.46 | 2082.71 → 2065.62 | 3802.53 → 2924.77 | 208.68 → 222.02 |
| sat_image C32 | 1039.44 → 1666.21 | 3070.65 → 3161.64 | 47.41 → 50.72 | 196.18 → 102.29 | 3565.24 → 3284.19 | 8059.35 → 4739.64 | 229.05 → 266.34 |
| sat_image C64 | 3170.50 → 2972.85 | 5853.12 → 5647.78 | 101.16 → 107.16 | 217.78 → 206.55 | 6546.37 → 6805.04 | 11893.99 → 9642.16 | 248.01 → 255.23 |
| sat_image C128 | 6627.55 → 6553.62 | 14145.66 → 14134.65 | 118.90 → 125.36 | 216.87 → 216.21 | 11821.63 → 11223.89 | 16321.78 → 16106.30 | 247.54 → 251.80 |
| sat_mixed C16 | 376.09 → 834.20 | 1240.81 → 1622.48 | 34.26 → 36.46 | 92.40 → 69.59 | 1998.95 → 2075.73 | 4069.66 → 2967.72 | 210.51 → 225.21 |
| sat_mixed C32 | 922.38 → 1272.73 | 2989.82 → 2439.89 | 57.54 → 63.42 | 199.42 → 112.48 | 3068.38 → 3398.06 | 7820.36 → 4823.99 | 239.45 → 266.25 |
| sat_mixed C64 | 3024.55 → 1960.09 | 5707.59 → 5781.69 | 120.19 → 122.76 | 196.75 → 201.04 | 6453.96 → 5920.88 | 11470.31 → 11240.38 | 255.83 → 275.77 |
| sat_mixed C128 | 6303.13 → 6252.25 | 13905.17 → 14634.16 | 134.98 → 141.36 | 214.76 → 250.69 | 11473.58 → 11239.05 | 16058.77 → 16633.13 | 253.31 → 243.00 |

Paired gate: 5/16 pass (not universally beneficial). In mixed C32, median TTFT and TPOT increase while tails improve. Cost = in-flight request estimate, not KV-aware scheduling.

Source: [r7 CSV](../data/r7_saturation_matrix.csv) · [r7cmp CSV](../data/r7_comparison.csv).

## R7 short-text saturation (single replica vs DP2)

| task | concurrency | requests | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP2_W8_RR_SAT_G32 | 16 | 256 | 213.76 | 419.67 | 31.48 | 60.49 | 1190.36 | 2141.64 | 344.08 |
| DP2_W8_RR_SAT_G32 | 32 | 256 | 489.78 | 966.83 | 44.95 | 102.11 | 1729.60 | 3880.24 | 428.45 |
| DP2_W8_RR_SAT_G32 | 64 | 256 | 1124.87 | 2560.73 | 70.01 | 109.09 | 3357.28 | 5577.22 | 509.06 |
| DP2_W8_RR_SAT_G32 | 128 | 256 | 2723.02 | 6322.82 | 73.58 | 116.42 | 5319.16 | 8379.97 | 499.81 |
| DP2_W8_COST_SAT_G32 | 16 | 256 | 421.52 | 680.81 | 28.71 | 45.91 | 1317.80 | 1833.76 | 367.62 |
| DP2_W8_COST_SAT_G32 | 32 | 256 | 669.13 | 1407.56 | 38.70 | 69.12 | 1890.44 | 2848.16 | 471.65 |
| DP2_W8_COST_SAT_G32 | 64 | 256 | 1387.55 | 2551.94 | 64.61 | 112.98 | 3353.72 | 4676.16 | 495.17 |
| DP2_W8_COST_SAT_G32 | 128 | 256 | 2628.86 | 6608.94 | 70.83 | 121.32 | 5621.80 | 8455.56 | 451.68 |
| TP1_W8_SAT_G32 | 16 | 256 | 578.00 | 1110.06 | 37.42 | 53.33 | 1819.21 | 2168.00 | 286.83 |
| TP1_W8_SAT_G32 | 32 | 256 | 1133.54 | 2074.54 | 57.57 | 88.88 | 3072.72 | 3743.84 | 353.28 |
| TP1_W8_SAT_G32 | 64 | 256 | 3796.48 | 5158.28 | 73.54 | 95.24 | 5859.24 | 7497.66 | 347.05 |
| TP1_W8_SAT_G32 | 128 | 256 | 5010.57 | 10980.49 | 76.35 | 97.60 | 7871.23 | 12757.31 | 332.24 |

At C64, DP2 RR has higher throughput and lower TTFT P95 than TP1, but higher TPOT P95. Different topology and replica count, not universal scaling.

## PP2 layer partition

| task | concurrency | requests | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PP2_G16 | 1 | 32 | 72.71 | 158.70 | 23.15 | 23.85 | 792.46 | 863.46 | 39.78 |
| PP2_G16 | 2 | 32 | 136.24 | 235.02 | 46.40 | 48.56 | 1569.22 | 1659.94 | 41.80 |
| PP2_G16 | 4 | 32 | 218.17 | 354.61 | 47.01 | 52.03 | 1696.70 | 1770.79 | 75.52 |
| PP2_G16 | 8 | 32 | 492.46 | 563.95 | 48.01 | 58.62 | 1996.32 | 2022.35 | 128.39 |
| PP2_G16 | 16 | 32 | 755.71 | 998.63 | 55.48 | 72.54 | 2489.18 | 2567.15 | 201.06 |

| task | concurrency | requests | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PP2_L16_20_G16 | 1 | 32 | 72.45 | 150.24 | 24.14 | 25.55 | 849.02 | 921.06 | 37.86 |
| PP2_L16_20_G16 | 2 | 32 | 152.96 | 225.14 | 48.74 | 51.74 | 1664.91 | 1744.23 | 40.69 |
| PP2_L16_20_G16 | 4 | 32 | 224.07 | 358.61 | 49.31 | 55.02 | 1823.13 | 1880.72 | 70.78 |
| PP2_L16_20_G16 | 8 | 32 | 490.36 | 594.67 | 51.23 | 65.36 | 2080.24 | 2177.05 | 122.23 |
| PP2_L16_20_G16 | 16 | 32 | 772.10 | 1080.35 | 64.81 | 82.33 | 2726.56 | 2798.18 | 184.12 |
| PP2_L20_16_G16 | 1 | 32 | 71.23 | 151.61 | 22.19 | 23.67 | 783.50 | 869.15 | 40.83 |
| PP2_L20_16_G16 | 2 | 32 | 130.74 | 235.55 | 44.69 | 48.24 | 1523.36 | 1635.33 | 42.92 |
| PP2_L20_16_G16 | 4 | 32 | 212.18 | 319.54 | 46.35 | 50.80 | 1672.65 | 1764.21 | 77.12 |
| PP2_L20_16_G16 | 8 | 32 | 505.85 | 580.71 | 47.10 | 59.86 | 1967.63 | 2050.33 | 129.94 |
| PP2_L20_16_G16 | 16 | 32 | 693.07 | 1006.80 | 53.28 | 69.98 | 2354.52 | 2466.81 | 212.58 |

18/18 is R6, 16/20 and 20/16 R7 old protocol; not a same-batch causal ablation. Both alternative partitions 0/20 gate. TP2 G32 and three real-context tasks skipped; no fabricated results.

## Workload characterization

Execution totals are summed from the aggregate matrices `r6_matrix.csv` and `r7_saturation_matrix.csv` only. The R6 gate table, the R7 comparison table and per-round tables are derived subsets and are not added again. Completion tokens use the frozen protocol length (32 output tokens per request, [methodology](benchmark_methodology.md)); the aggregate CSVs store prompt totals but no completion column.

### R6 fixed-concurrency pool

| Workload | Conditions | Formal requests | Prompt tokens (executed) | Completion tokens (executed) | Avg input (tok/req) | Avg output (tok/req) | Frozen pool entries (requests) | Frozen pool prompt tokens | Frozen pool completion tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text | 55 | 1760 | 334455 | 56320 | 190.03 | 32.00 | 32 | 6081 | 1024 |
| long | 55 | 1760 | 2150390 | 56320 | 1221.81 | 32.00 | 32 | 39098 | 1024 |
| image | 55 | 1760 | 835175 | 56320 | 474.53 | 32.00 | 32 | 15185 | 1024 |
| mixed | 55 | 1760 | 1053635 | 56320 | 598.66 | 32.00 | 32 | 19157 | 1024 |

R6 uses four 32-entry frozen workload pools (text, long, image, mixed). Each workload is replayed by 11 tasks × 5 concurrencies = 55 conditions × 32 requests = 1,760 formal requests. The frozen-pool columns count each pool once; no cross-pool Sample-ID de-duplication is performed, because mixed pools reuse text/long/image samples.

### R7 saturation pool

| Workload | Conditions | Formal requests | Prompt tokens (executed) | Completion tokens (executed) | Avg input (tok/req) | Avg output (tok/req) | Frozen pool entries (requests) | Frozen pool prompt tokens | Frozen pool completion tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sat_text | 16 | 4096 | 1347488 | 131072 | 328.98 | 32.00 | 128 | 42109 | 4096 |
| sat_long | 16 | 4096 | 5118880 | 131072 | 1249.73 | 32.00 | 128 | 159965 | 4096 |
| sat_image | 16 | 4096 | 1990496 | 131072 | 485.96 | 32.00 | 128 | 62203 | 4096 |
| sat_mixed | 16 | 4096 | 2420448 | 131072 | 590.93 | 32.00 | 128 | 75639 | 4096 |

R7 saturation adds four 128-entry frozen workload pools; each condition runs two waves (256 requests) over the same pool. The saturation matrix mixes G16 and G32 graph-capture configurations and must not be labeled uniformly G32.

| Saturation task | graph_max (CUDA Graph capture) | max_num_seqs_per_engine (per-engine cap) | Global client concurrency |
| --- | --- | --- | --- |
| DP2_W8_RR_SAT_G32 | 32 | 32 | 16,32,64,128 |
| DP2_W8_COST_SAT_G32 | 32 | 32 | 16,32,64,128 |
| TP1_W8_SAT_G32 | 32 | 32 | 16,32,64,128 |
| DP2_W8_RR_SAT_G16 | 16 | 32 | 16,32,64,128 |

Here `graph_max` is the CUDA Graph capture size, `max_num_seqs_per_engine` the per-engine scheduling cap, and global concurrency is the client-side concurrency. Admission ranges in [mg04_supervisor.py.txt](../benchmarks/reference/mg04_supervisor.py.txt): `SAT_BINS = {'sat_text': (16, 512), 'sat_long': (768, 3500)}`; `CTX_BINS = {'ctx4k': (3072, 4000), 'ctx8k': (6144, 8100), 'ctx16k': (12288, 16200), 'ctx32k': (24576, 32600)}`. These are selection (admission) bins, not measured sample minimum/maximum lengths; the averages above are derived from CSV prompt totals.

R7 old/protocol rows (PP2 partitions, NCCL ablations) replay the R6 32-entry pools: 128 conditions, 4096 formal requests, 2486582 prompt and 131072 completion tokens. They add no new frozen-pool entries and are excluded from the R7 saturation pool count. Frozen-pool sums are per workload pool; no cross-pool Sample-ID de-duplication is performed, and mixed pools intentionally reuse text/long/image samples.

## Full matrices

- [R6: all 220 aggregate rows](latency_r6_full.md)
- [R7: all 192 aggregate rows](latency_r7_full.md)
- [Protocol and evidence grading](benchmark_methodology.md)
