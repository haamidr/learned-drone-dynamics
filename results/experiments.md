# Experiment results (2026-11-15)

Position error in **cm**, mean ± std over seeds [0, 1, 2] (n = runs found).
Same 50 test flights for every model, 10-step warmup. Columns: true sideways
wind / prediction horizon. Regenerate with `python -m src.experiments summary`.

| experiment | n | 0 N @ 1 s | 0 N @ 2.5 s | 0.5 N @ 1 s | 0.5 N @ 2.5 s | 1 N @ 1 s | 1 N @ 2.5 s |
|---|---|---|---|---|---|---|---|
| nominal | 3 | 0.11 ± 0.04 | 2.15 ± 0.33 | 50.02 ± 0.07 | 314.33 ± 3.67 | 100.06 ± 0.08 | 627.37 ± 5.46 |
| linear | 3 | 16.05 ± 0.02 | 100.02 ± 0.14 | 51.97 ± 0.01 | 319.77 ± 0.07 | 100.13 ± 0.01 | 616.06 ± 0.09 |
| mixed-wind | 3 | 9.34 ± 0.05 | 51.11 ± 12.90 | 33.40 ± 1.20 | 237.96 ± 13.99 | 65.29 ± 1.19 | 450.00 ± 20.56 |
| wind-input | 3 | 0.14 ± 0.02 | 4.19 ± 1.03 | 0.14 ± 0.08 | 4.90 ± 3.08 | 0.16 ± 0.08 | 3.60 ± 0.42 |
| history | 3 | 0.16 ± 0.07 | 3.32 ± 0.60 | 0.17 ± 0.05 | 4.51 ± 1.32 | 0.28 ± 0.09 | 3.78 ± 2.25 |
| finetune-0.5N | 3 | 50.05 ± 0.14 | 312.88 ± 4.11 | 0.12 ± 0.08 | 2.52 ± 0.95 | 49.94 ± 0.08 | 314.46 ± 2.49 |
| scratch-0.5N | 3 | 50.00 ± 0.91 | 308.76 ± 24.56 | 1.12 ± 0.11 | 28.81 ± 5.02 | 50.06 ± 1.05 | 294.83 ± 32.88 |

Per-seed values (cm), for checking how much single runs vary:

- **nominal**: 0 N @ 1 s: 0.10, 0.15, 0.07; 0 N @ 2.5 s: 2.07, 2.51, 1.86; 0.5 N @ 1 s: 50.02, 49.95, 50.09; 0.5 N @ 2.5 s: 310.61, 314.42, 317.95; 1 N @ 1 s: 100.00, 100.01, 100.15; 1 N @ 2.5 s: 621.08, 630.16, 630.86
- **linear**: 0 N @ 1 s: 16.07, 16.06, 16.03; 0 N @ 2.5 s: 100.11, 100.09, 99.87; 0.5 N @ 1 s: 51.97, 51.97, 51.99; 0.5 N @ 2.5 s: 319.76, 319.70, 319.85; 1 N @ 1 s: 100.12, 100.12, 100.14; 1 N @ 2.5 s: 616.10, 615.95, 616.12
- **mixed-wind**: 0 N @ 1 s: 9.37, 9.37, 9.28; 0 N @ 2.5 s: 57.42, 59.64, 36.26; 0.5 N @ 1 s: 33.42, 32.19, 34.60; 0.5 N @ 2.5 s: 224.54, 252.46, 236.89; 1 N @ 1 s: 65.14, 64.18, 66.55; 1 N @ 2.5 s: 429.45, 449.98, 470.57
- **wind-input**: 0 N @ 1 s: 0.12, 0.13, 0.16; 0 N @ 2.5 s: 3.91, 5.33, 3.34; 0.5 N @ 1 s: 0.11, 0.08, 0.24; 0.5 N @ 2.5 s: 8.38, 3.82, 2.50; 1 N @ 1 s: 0.25, 0.14, 0.10; 1 N @ 2.5 s: 3.67, 3.15, 3.99
- **history**: 0 N @ 1 s: 0.17, 0.22, 0.09; 0 N @ 2.5 s: 3.17, 3.99, 2.82; 0.5 N @ 1 s: 0.22, 0.17, 0.13; 0.5 N @ 2.5 s: 3.47, 6.00, 4.06; 1 N @ 1 s: 0.38, 0.20, 0.26; 1 N @ 2.5 s: 3.04, 6.30, 1.99
- **finetune-0.5N**: 0 N @ 1 s: 49.90, 50.18, 50.09; 0 N @ 2.5 s: 309.08, 317.24, 312.32; 0.5 N @ 1 s: 0.08, 0.21, 0.07; 0.5 N @ 2.5 s: 1.75, 2.25, 3.58; 1 N @ 1 s: 49.94, 49.85, 50.01; 1 N @ 2.5 s: 312.35, 313.84, 317.20
- **scratch-0.5N**: 0 N @ 1 s: 50.38, 48.97, 50.66; 0 N @ 2.5 s: 324.40, 280.45, 321.42; 0.5 N @ 1 s: 1.00, 1.19, 1.19; 0.5 N @ 2.5 s: 29.45, 33.48, 23.50; 1 N @ 1 s: 49.19, 51.23, 49.76; 1 N @ 2.5 s: 270.18, 332.17, 282.15

Experiments:

- **nominal**: no wind in training data
- **linear**: least-squares linear model, nominal data
- **mixed-wind**: random wind in data, model not told the wind
- **wind-input**: random wind in data, true wind given as input
- **history**: random wind in data, wind inferred from last 10 steps
- **finetune-0.5N**: nominal model fine-tuned on 20 flights at 0.5 N
- **scratch-0.5N**: trained from scratch on the same 20 flights
