# Head-to-head: clean (leak < 0.7, n=6) vs leaky (n=24) test sets

Mean AUROC difference A - B in points. FLIP = the mean difference changes sign between the groups. 'dd' = clean minus leaky difference with a 95% bootstrap interval over sets; *sig* if the interval excludes 0.

| A | B | A-B clean | A-B leaky | A wins clean | A wins leaky | dd [95% CI] | flip | sig |
|---|---|---|---|---|---|---|---|---|
| Forensics Adapter | UnivFD linear | +15.6 | -3.6 | 6/6 | 11/24 | +19.2 [+14.5, +23.8] | FLIP | sig |
| UnivFD linear | SBI | -6.3 | +12.6 | 0/6 | 22/24 | -18.8 [-25.6, -12.4] | FLIP | sig |
| UnivFD linear | B16 A1 (90ep) | -11.0 | +1.4 | 0/6 | 14/24 | -12.4 [-16.0, -9.0] | FLIP | sig |
| L14 A1 | UnivFD linear | +16.4 | +4.3 | 6/6 | 16/24 | +12.1 [+7.9, +16.6] |  | sig |
| Forensics Adapter | DFB srm | +15.1 | +4.3 | 6/6 | 13/24 | +10.7 [+4.3, +17.2] |  | sig |
| SBI | DFB srm | +5.7 | -4.7 | 4/6 | 9/24 | +10.4 [+2.3, +18.9] | FLIP | sig |
| Effort | Forensics Adapter | -1.6 | +8.4 | 2/6 | 20/24 | -10.1 [-14.0, -6.4] | FLIP | sig |
| Forensics Adapter | DFB ucf | +14.9 | +4.8 | 6/6 | 18/24 | +10.1 [+3.1, +16.7] |  | sig |
| L14 A2 recon | Forensics Adapter | +0.1 | +10.0 | 5/6 | 21/24 | -9.9 [-14.1, -5.8] |  | sig |
| Effort | SBI | +7.7 | +17.5 | 6/6 | 24/24 | -9.7 [-16.4, -3.7] |  | sig |
| SBI | DFB ucf | +5.5 | -4.2 | 5/6 | 8/24 | +9.7 [+1.8, +17.4] | FLIP | sig |
| L14 A2 recon | SBI | +9.5 | +19.0 | 6/6 | 24/24 | -9.5 [-15.9, -3.9] |  | sig |
| L14 A2 recon | UnivFD linear | +15.7 | +6.4 | 6/6 | 18/24 | +9.3 [+5.6, +13.2] |  | sig |
| UnivFD linear | DFB ucf | -0.7 | +8.4 | 2/6 | 19/24 | -9.1 [-14.1, -4.4] | FLIP | sig |
| Effort | UnivFD linear | +14.0 | +4.9 | 6/6 | 21/24 | +9.1 [+5.4, +13.2] |  | sig |
| UnivFD linear | DFB srm | -0.5 | +7.9 | 3/6 | 18/24 | -8.5 [-13.3, -3.9] | FLIP | sig |
| L14 A1 | Forensics Adapter | +0.8 | +7.8 | 5/6 | 21/24 | -7.1 [-10.9, -3.6] |  | sig |
| Forensics Adapter | B16 A1 (90ep) | +4.6 | -2.2 | 5/6 | 11/24 | +6.8 [+2.7, +11.2] | FLIP | sig |
| L14 A1 | SBI | +10.1 | +16.9 | 6/6 | 24/24 | -6.7 [-13.1, -1.2] |  | sig |
| SBI | B16 A1 (90ep) | -4.8 | -11.2 | 1/6 | 3/24 | +6.5 [+1.0, +12.4] |  | sig |
| B16 A1 (90ep) | DFB srm | +10.5 | +6.6 | 6/6 | 17/24 | +3.9 [-1.8, +9.7] |  |  |
| L14 A1 | DFB srm | +15.9 | +12.2 | 6/6 | 19/24 | +3.7 [-3.1, +10.4] |  |  |
| Effort | B16 A1 (90ep) | +2.9 | +6.2 | 5/6 | 20/24 | -3.3 [-7.5, +0.9] |  |  |
| B16 A1 (90ep) | DFB ucf | +10.3 | +7.0 | 6/6 | 19/24 | +3.3 [-1.3, +7.9] |  |  |
| L14 A2 recon | B16 A1 (90ep) | +4.7 | +7.8 | 6/6 | 20/24 | -3.1 [-7.0, +0.8] |  |  |
| L14 A1 | Effort | +2.4 | -0.6 | 6/6 | 11/24 | +3.0 [-0.5, +7.0] | FLIP |  |
| L14 A1 | DFB ucf | +15.7 | +12.6 | 6/6 | 22/24 | +3.0 [-3.3, +9.4] |  |  |
| L14 A1 | L14 A2 recon | +0.7 | -2.2 | 5/6 | 8/24 | +2.8 [+0.2, +5.7] | FLIP | sig |
| L14 A2 recon | DFB srm | +15.2 | +14.3 | 6/6 | 21/24 | +0.9 [-5.7, +7.3] |  |  |
| DFB srm | DFB ucf | -0.2 | +0.5 | 4/6 | 9/24 | -0.7 [-4.6, +3.1] | FLIP |  |
| Effort | DFB srm | +13.4 | +12.8 | 6/6 | 18/24 | +0.7 [-6.0, +7.2] |  |  |
| Forensics Adapter | SBI | +9.4 | +9.0 | 6/6 | 17/24 | +0.3 [-5.6, +5.9] |  |  |
| L14 A1 | B16 A1 (90ep) | +5.4 | +5.6 | 6/6 | 22/24 | -0.3 [-3.4, +3.0] |  |  |
| L14 A2 recon | Effort | +1.7 | +1.5 | 6/6 | 16/24 | +0.2 [-2.8, +3.3] |  |  |
| L14 A2 recon | DFB ucf | +15.0 | +14.8 | 6/6 | 22/24 | +0.2 [-6.4, +6.8] |  |  |
| Effort | DFB ucf | +13.2 | +13.2 | 6/6 | 19/24 | -0.0 [-6.9, +7.0] |  |  |

12 of 36 pairs flip sign; 21 of 36 have a difference-of-differences whose interval excludes 0; 10 are both.
