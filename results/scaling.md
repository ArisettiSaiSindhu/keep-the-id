# Timings as the scene grows

Measured with `python -m evaluation.scaling` in Docker on an ASUS Vivobook (Intel Core i7-1255U, 16 GB, Windows 11).

| Targets | Kalman predict | IoU table | Hungarian | Kalman update | Whole tracker frame |
|---|---|---|---|---|---|
| 20 | 1.04 ms | 0.04 ms | 0.00 ms | 0.78 ms | 1.94 ms |
| 50 | 1.39 ms | 0.16 ms | 0.02 ms | 1.37 ms | 3.34 ms |
| 100 | 2.76 ms | 0.32 ms | 0.05 ms | 2.27 ms | 6.96 ms |
| 200 | 5.37 ms | 1.94 ms | 0.20 ms | 4.48 ms | 14.66 ms |
| 500 | 13.78 ms | 13.54 ms | 1.76 ms | 11.82 ms | 42.07 ms |

Per frame, whatever the crowd: detector 14.9 ms, camera motion 2.7 ms.
