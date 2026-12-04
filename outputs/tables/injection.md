# Injection test: AUROC change when only one class is degraded

24 of 24 detectors evaluated on all 4 clean sets x 5 variants. Values are mean video AUROC over Celeb-DF, DFDCP, DFD, DFDC.
Change = variant minus base, in AUROC points. 'shortcut response' = (fake_x - real_x) / 2 for resolution (down) and compression (jpeg): positive = lower quality is read as 'fake'.

| detector | base | real_down | fake_down | real_jpeg | fake_jpeg | response (resolution) | response (JPEG) |
|---|---|---|---|---|---|---|---|
| L14 A1 | 0.908 | +1.2 | -3.2 | -5.0 | +0.6 | -2.2 | +2.8 |
| L14 A2 recon | 0.908 | +0.7 | -3.4 | -8.8 | +2.9 | -2.1 | +5.8 |
| B16 A1 (90ep) | 0.859 | +0.3 | -2.7 | -6.0 | +0.3 | -1.5 | +3.2 |
| B16 A1 (12ep) | 0.846 | -1.1 | -1.6 | -12.2 | +3.5 | -0.3 | +7.8 |
| B16 A2 (12ep) | 0.829 | -2.8 | +0.3 | -13.0 | +4.1 | +1.6 | +8.5 |
| B16 A2f (12ep) | 0.825 | -2.9 | +0.6 | -12.7 | +4.1 | +1.7 | +8.4 |
| Effort | 0.888 | -2.0 | -0.4 | -0.7 | -9.0 | +0.8 | -4.1 |
| Forensics Adapter | 0.915 | +0.4 | -2.2 | +1.9 | -8.4 | -1.3 | -5.1 |
| SBI | 0.824 | -0.5 | -0.2 | +2.8 | -8.6 | +0.2 | -5.7 |
| Xception (DFB-ckpt) | 0.770 | +2.6 | -4.4 | +12.3 | -26.2 | -3.5 | -19.2 |
| UnivFD linear | 0.747 | -16.4 | +9.6 | +19.1 | -42.1 | +13.0 | -30.6 |
| UnivFD kNN | 0.625 | +0.2 | -2.7 | +1.5 | -5.6 | -1.5 | -3.6 |
| DFB ucf | 0.747 | +2.0 | -4.2 | +10.1 | -17.1 | -3.1 | -13.6 |
| DFB srm | 0.747 | +3.5 | -6.2 | +11.5 | -24.0 | -4.8 | -17.8 |
| DFB spsl | 0.743 | +3.1 | -6.1 | -2.8 | -2.8 | -4.6 | -0.0 |
| DFB f3net | 0.742 | +2.1 | -4.0 | +11.3 | -22.8 | -3.0 | -17.1 |
| DFB core | 0.764 | -1.1 | -1.3 | +9.7 | -17.0 | -0.1 | -13.4 |
| DFB recce | 0.750 | -0.1 | -1.8 | +16.1 | -32.7 | -0.8 | -24.4 |
| DFB effnb4 | 0.725 | +0.1 | -1.9 | +6.9 | -15.5 | -1.0 | -11.2 |
| DFB capsule | 0.684 | -5.0 | +2.5 | +13.3 | -21.1 | +3.8 | -17.2 |
| DFB ffd | 0.744 | +5.6 | -7.6 | +10.6 | -18.4 | -6.6 | -14.5 |
| DFB cnnaug | 0.575 | -1.3 | +0.5 | +3.6 | -4.6 | +0.9 | -4.1 |
| DFB meso4 | 0.486 | -0.7 | +0.5 | +0.8 | -0.8 | +0.6 | -0.8 |
| DFB meso4incep | 0.678 | -4.0 | +3.1 | +6.9 | -10.2 | +3.5 | -8.6 |

17 of 24 detectors have a response of 5 AUROC points or more for at least one intervention: L14 A2 recon, B16 A1 (12ep), B16 A2 (12ep), B16 A2f (12ep), Forensics Adapter, SBI, Xception (DFB-ckpt), UnivFD linear, DFB ucf, DFB srm, DFB f3net, DFB core, DFB recce, DFB effnb4, DFB capsule, DFB ffd, DFB meso4incep.

Responses of 5 points or more with the same sign in all four sets: B16 A1 (12ep) (JPEG, +7.8, same sign in 4/4 sets); Forensics Adapter (JPEG, -5.1, same sign in 4/4 sets); Xception (DFB-ckpt) (JPEG, -19.2, same sign in 4/4 sets); UnivFD linear (resolution, +13.0, same sign in 4/4 sets); UnivFD linear (JPEG, -30.6, same sign in 4/4 sets); DFB ucf (JPEG, -13.6, same sign in 4/4 sets); DFB srm (JPEG, -17.8, same sign in 4/4 sets); DFB f3net (JPEG, -17.1, same sign in 4/4 sets); DFB core (JPEG, -13.4, same sign in 4/4 sets); DFB recce (JPEG, -24.4, same sign in 4/4 sets); DFB effnb4 (JPEG, -11.2, same sign in 4/4 sets); DFB capsule (JPEG, -17.2, same sign in 4/4 sets); DFB ffd (resolution, -6.6, same sign in 4/4 sets); DFB ffd (JPEG, -14.5, same sign in 4/4 sets); DFB meso4incep (JPEG, -8.6, same sign in 4/4 sets).
