# All models – results

Run: 2026-12-16 23:59

Train: data/train.csv – 978 windows, 2 normal sessions, dropped {'low_valid_frac': 6}

Test: data/test.csv – 1422 windows, 12 sessions, dropped {'low_valid_frac': 54, 'rpm_out_of_range': 4}

## Summary

Team split = test.csv. `rot_` columns = each normal session held out in turn (fairer test).

```
           model  normal_alarm_%  false_alarms_per_h load_caught loose_caught  load_windows_in_alarm_%  median_delay_s  rot_normal_alarm_%_avg  rot_normal_alarm_%_worst rot_load_caught rot_loose_caught
isolation_forest             0.0                 0.0         2/2          4/9                     14.0            21.0                     0.0                       0.0            100%              37%
     mahalanobis             4.0                24.0         2/2          0/9                     85.0             6.0                     5.1                      10.3            100%              37%
             lof             0.0                 0.0         2/2          0/9                     81.0             7.0                     7.6                      22.2            100%              33%
             knn             0.0                 0.0         2/2          0/9                     82.0             7.0                     5.9                      16.9            100%              44%
           ocsvm            39.3               156.0         2/2          9/9                     96.0             5.0                    54.5                      99.5            100%             100%
             gmm             0.0                 0.0         2/2          5/9                     89.0            17.0                    26.3                      77.0            100%              70%
             pca             0.0                 0.0         2/2          0/9                     89.0             5.5                     0.8                       2.5            100%              19%
          if_pca             0.0                 0.0         2/2          4/9                     89.0            12.0                     0.8                       2.5            100%              48%
         all_any            39.3               156.0         2/2          9/9                     96.0             5.0                    54.5                      99.5            100%             100%
        all_vote             0.0                 0.0         2/2          0/9                     87.0             6.0                     5.9                      16.6            100%              44%
     all_average             0.0                 0.0         2/2          0/9                     87.0             6.0                     9.7                      28.0            100%              48%
```

## How to choose

1. Normal alarms first: avg <= 2 % and worst close to 2 % (no false alarms on another day).
2. Then the most faults caught (load and loose screw).
3. Then load windows in alarm % (how strongly and steadily it reacts).

Use it: `python run_all_models.py --use <model>`

## My choice

Model: ______  Reason: ______________________

## Full reports

```
===== isolation_forest – random trees; how easily a window is isolated =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 55%   (target >= 90 %)
Median detection time:   21 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2      1.00         0.14            45.0        31.95
fault_loose_screw         9      0.44         0.09            17.0        31.18
normal                    1      0.00         0.00             NaN        16.30
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         13.9                 0.20
session_16 fault_loose_screw      0.7      True      4.0     0.116279         35.1                 0.21
session_17 fault_loose_screw      0.8      True     18.0     0.065217         34.4                 0.07
session_18 fault_loose_screw      0.7      True     24.0     0.384615         47.9                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         36.5                 0.12
session_20 fault_loose_screw      0.8      True     16.0     0.250000         44.4                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         29.1                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         15.8                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         23.5                 0.00
session_24        fault_load      7.2      True     36.0     0.112644         32.9                 0.05
 session_7            normal      5.0     False      NaN     0.000000         16.3                 0.06
 session_9        fault_load      4.6      True     54.0     0.163043         31.0                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== mahalanobis – distance from normal using feature correlations =====
Normal test data: 5.0 min
  windows in alarm:    3.96%   (target <= 2 %)
  false alarms / hour: 24.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   6 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.85             6.0        78.45
fault_loose_screw         9       0.0         0.00             NaN        21.57
normal                    1       1.0         0.04            16.0        18.00
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000          9.2                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000         19.4                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         24.6                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         30.2                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         28.0                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000         30.7                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         20.3                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         11.9                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         19.8                 0.00
session_24        fault_load      7.2      True     10.0     0.898851         80.2                 0.05
 session_7            normal      5.0      True     16.0     0.039604         18.0                 0.06
 session_9        fault_load      4.6      True      2.0     0.804348         76.7                 0.34
  [FAIL] normal alarms <= 2 % of windows
  [FAIL] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== lof – local density compared with neighbours =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   7 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.81             7.0        76.70
fault_loose_screw         9       0.0         0.00             NaN        11.31
normal                    1       0.0         0.00             NaN         5.70
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000          8.3                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000          9.5                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         14.3                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         15.0                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         13.6                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000          9.6                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000          5.8                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         10.4                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         15.3                 0.00
session_24        fault_load      7.2      True     12.0     0.875862         79.2                 0.05
 session_7            normal      5.0     False      NaN     0.000000          5.7                 0.06
 session_9        fault_load      4.6      True      2.0     0.739130         74.2                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== knn – mean distance to the 10 nearest normal windows =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   7 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.82             7.0        76.55
fault_loose_screw         9       0.0         0.00             NaN        20.14
normal                    1       0.0         0.00             NaN        11.50
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         10.6                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000         19.6                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         23.9                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         30.2                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         24.8                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000         25.6                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         16.2                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         12.1                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         18.3                 0.00
session_24        fault_load      7.2      True     12.0     0.875862         78.5                 0.05
 session_7            normal      5.0     False      NaN     0.000000         11.5                 0.06
 session_9        fault_load      4.6      True      2.0     0.768116         74.6                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== ocsvm – smooth boundary around normal =====
Normal test data: 5.0 min
  windows in alarm:    39.27%   (target <= 2 %)
  false alarms / hour: 156.0   (target <= 1)
Fault sessions detected: 100%   (target >= 90 %)
Median detection time:   5 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.96             5.0        82.45
fault_loose_screw         9       1.0         0.70             5.0        55.46
normal                    1       1.0         0.39             5.0        36.70
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8      True     40.0     0.163265         25.0                 0.20
session_16 fault_loose_screw      0.7      True      4.0     0.744186         54.9                 0.21
session_17 fault_loose_screw      0.8      True      6.0     0.869565         65.6                 0.07
session_18 fault_loose_screw      0.7      True      3.0     0.923077         75.5                 0.05
session_19 fault_loose_screw      0.7      True      2.0     0.952381         67.9                 0.12
session_20 fault_loose_screw      0.8      True      2.0     0.958333         70.7                 0.06
session_21 fault_loose_screw      0.8      True     14.0     0.695652         52.2                 0.04
session_22 fault_loose_screw      0.8      True      5.0     0.163265         28.5                 0.00
session_23 fault_loose_screw      0.8      True      9.0     0.804348         58.8                 0.00
session_24        fault_load      7.2      True      8.0     0.958621         83.3                 0.05
 session_7            normal      5.0      True      5.0     0.392739         36.7                 0.06
 session_9        fault_load      4.6      True      2.0     0.956522         81.6                 0.34
  [FAIL] normal alarms <= 2 % of windows
  [FAIL] false alarms <= 1 per hour
  [PASS] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== gmm – likelihood under several normal clusters =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 64%   (target >= 90 %)
Median detection time:   17 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2      1.00         0.89             5.0        85.30
fault_loose_screw         9      0.56         0.15            22.0        35.77
normal                    1      0.00         0.00             NaN        13.20
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         19.9                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000         30.9                 0.21
session_17 fault_loose_screw      0.8      True     15.0     0.369565         45.5                 0.07
session_18 fault_loose_screw      0.7      True     25.0     0.282051         43.3                 0.05
session_19 fault_loose_screw      0.7      True     17.0     0.357143         49.5                 0.12
session_20 fault_loose_screw      0.8      True     28.0     0.104167         40.4                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         28.3                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         28.7                 0.00
session_23 fault_loose_screw      0.8      True     22.0     0.195652         35.4                 0.00
session_24        fault_load      7.2      True      8.0     0.921839         87.4                 0.05
 session_7            normal      5.0     False      NaN     0.000000         13.2                 0.06
 session_9        fault_load      4.6      True      2.0     0.858696         83.2                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== pca – breaks the usual relations between features =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   6 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.89             5.5        83.90
fault_loose_screw         9       0.0         0.00             NaN        15.87
normal                    1       0.0         0.00             NaN        11.30
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         10.2                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000          8.0                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         35.1                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         14.1                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         13.7                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000         13.2                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000          7.9                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         15.6                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         25.0                 0.00
session_24        fault_load      7.2      True      9.0     0.914943         85.7                 0.05
 session_7            normal      5.0     False      NaN     0.000000         11.3                 0.06
 session_9        fault_load      4.6      True      2.0     0.855072         82.1                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== if_pca – Isolation Forest OR PCA =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 55%   (target >= 90 %)
Median detection time:   12 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2      1.00         0.89             5.5        84.95
fault_loose_screw         9      0.44         0.10            15.5        33.98
normal                    1      0.00         0.00             NaN        20.00
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         16.5                 0.20
session_16 fault_loose_screw      0.7      True      4.0     0.116279         35.2                 0.21
session_17 fault_loose_screw      0.8      True     15.0     0.130435         40.3                 0.07
session_18 fault_loose_screw      0.7      True     24.0     0.384615         47.9                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         37.7                 0.12
session_20 fault_loose_screw      0.8      True     16.0     0.250000         44.5                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         29.1                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         21.1                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         33.5                 0.00
session_24        fault_load      7.2      True      9.0     0.914943         86.8                 0.05
 session_7            normal      5.0     False      NaN     0.000000         20.0                 0.06
 session_9        fault_load      4.6      True      2.0     0.862319         83.1                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== all_any – all 7, alarm if any alarms =====
Normal test data: 5.0 min
  windows in alarm:    39.27%   (target <= 2 %)
  false alarms / hour: 156.0   (target <= 1)
Fault sessions detected: 100%   (target >= 90 %)
Median detection time:   5 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.96             5.0        90.35
fault_loose_screw         9       1.0         0.70             5.0        57.38
normal                    1       1.0         0.39             5.0        39.10
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8      True     40.0     0.163265         29.3                 0.20
session_16 fault_loose_screw      0.7      True      4.0     0.744186         55.8                 0.21
session_17 fault_loose_screw      0.8      True      6.0     0.869565         65.8                 0.07
session_18 fault_loose_screw      0.7      True      3.0     0.923077         75.7                 0.05
session_19 fault_loose_screw      0.7      True      2.0     0.952381         68.6                 0.12
session_20 fault_loose_screw      0.8      True      2.0     0.958333         71.1                 0.06
session_21 fault_loose_screw      0.8      True     14.0     0.695652         52.7                 0.04
session_22 fault_loose_screw      0.8      True      5.0     0.163265         37.2                 0.00
session_23 fault_loose_screw      0.8      True      9.0     0.804348         60.2                 0.00
session_24        fault_load      7.2      True      8.0     0.958621         91.3                 0.05
 session_7            normal      5.0      True      5.0     0.392739         39.1                 0.06
 session_9        fault_load      4.6      True      2.0     0.956522         89.4                 0.34
  [FAIL] normal alarms <= 2 % of windows
  [FAIL] false alarms <= 1 per hour
  [PASS] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== all_vote – all 7, alarm if the majority agrees =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   6 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.87             6.0        78.65
fault_loose_screw         9       0.0         0.00             NaN        23.69
normal                    1       0.0         0.00             NaN        13.20
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         11.7                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000         21.5                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         30.9                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         32.5                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         28.9                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000         30.3                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         20.3                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         14.1                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         23.0                 0.00
session_24        fault_load      7.2      True     10.0     0.912644         80.5                 0.05
 session_7            normal      5.0     False      NaN     0.000000         13.2                 0.06
 session_9        fault_load      4.6      True      2.0     0.822464         76.8                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

```
===== all_average – all 7, average health index above 50 =====
Normal test data: 5.0 min
  windows in alarm:    0.00%   (target <= 2 %)
  false alarms / hour: 0.0   (target <= 1)
Fault sessions detected: 18%   (target >= 90 %)
Median detection time:   6 s
                   sessions  detected  alarm_share  median_delay_s  mean_health
condition                                                                      
fault_load                2       1.0         0.87             6.0        73.60
fault_loose_screw         9       0.0         0.00             NaN        27.32
normal                    1       0.0         0.00             NaN        16.10
   session         condition  minutes  detected  delay_s  alarm_share  mean_health  outside_speed_share
session_15 fault_loose_screw      0.8     False      NaN     0.000000         13.9                 0.20
session_16 fault_loose_screw      0.7     False      NaN     0.000000         25.3                 0.21
session_17 fault_loose_screw      0.8     False      NaN     0.000000         34.8                 0.07
session_18 fault_loose_screw      0.7     False      NaN     0.000000         36.6                 0.05
session_19 fault_loose_screw      0.7     False      NaN     0.000000         33.4                 0.12
session_20 fault_loose_screw      0.8     False      NaN     0.000000         33.5                 0.06
session_21 fault_loose_screw      0.8     False      NaN     0.000000         22.8                 0.04
session_22 fault_loose_screw      0.8     False      NaN     0.000000         17.6                 0.00
session_23 fault_loose_screw      0.8     False      NaN     0.000000         28.0                 0.00
session_24        fault_load      7.2      True     10.0     0.912644         75.3                 0.05
 session_7            normal      5.0     False      NaN     0.000000         16.1                 0.06
 session_9        fault_load      4.6      True      2.0     0.833333         71.9                 0.34
  [PASS] normal alarms <= 2 % of windows
  [PASS] false alarms <= 1 per hour
  [FAIL] faults detected >= 90 %
  Note: under 1 hour of normal test data, so the per-hour figure is rough.
```

