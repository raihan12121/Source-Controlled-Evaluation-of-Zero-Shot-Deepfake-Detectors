# Phase 4 / E1: same-pipeline real-vs-real control (scripts/92_real_control.py)

Probe AUROC, 46 features, grouped 5-fold by real video, mean of 5 repeats. control = original real crops vs the same real frames after the set's non-generative processing; real-vs-fake = the set's own probe, same code. CI = group bootstrap 95%; null95 = 95th percentile of 20 label swaps within pairs.

| set | processing | control all [95% CI] | null95 | control w/o file size | control border | real-vs-fake all [95% CI] | real-vs-fake border |
|---|---|---|---|---|---|---|---|
| celebdf | full frame, mpeg4 877 kb/s | 0.529 [0.525, 0.549] | 0.507 | 0.514 | 0.504 | 0.606 [0.580, 0.665] | 0.568 |
| celebdfpp_AniTalker | square 256x256, face 0.45 of width, h264 65 kb/s | 0.748 [0.736, 0.784] | 0.521 | 0.730 | 0.674 | 0.571 [0.510, 0.655] | 0.570 |
| celebdfpp_BlendFace | full frame, h264 2024 kb/s | 0.581 [0.576, 0.606] | 0.518 | 0.578 | 0.568 | 0.708 [0.653, 0.777] | 0.677 |
| celebdfpp_DaGAN | square 256x256, face 0.48 of width, h264 81 kb/s | 0.802 [0.790, 0.837] | 0.517 | 0.791 | 0.740 | 0.816 [0.767, 0.890] | 0.763 |
| celebdfpp_EDTalk | square 256x256, face 0.51 of width, h264 979 kb/s | 0.825 [0.804, 0.860] | 0.525 | 0.826 | 0.808 | 0.854 [0.801, 0.915] | 0.750 |
| celebdfpp_EchoMimic | square 512x512, face 0.50 of width, h264 344 kb/s | 0.873 [0.857, 0.902] | 0.514 | 0.872 | 0.837 | 0.735 [0.674, 0.831] | 0.771 |
| celebdfpp_FLOAT | square 512x512, face 0.45 of width, h264 994 kb/s | 0.738 [0.727, 0.776] | 0.509 | 0.740 | 0.696 | 0.750 [0.698, 0.835] | 0.667 |
| celebdfpp_FSRT | square 256x256, face 0.48 of width, h264 55 kb/s | 0.822 [0.812, 0.855] | 0.513 | 0.810 | 0.743 | 0.900 [0.858, 0.953] | 0.781 |
| celebdfpp_GHOST | full frame, h264 2221 kb/s | 0.584 [0.580, 0.610] | 0.519 | 0.584 | 0.570 | 0.590 [0.526, 0.657] | 0.561 |
| celebdfpp_HifiFace | full frame, h264 1880 kb/s | 0.584 [0.578, 0.610] | 0.512 | 0.585 | 0.574 | 0.653 [0.575, 0.731] | 0.638 |
| celebdfpp_HyperReenact | square 256x256, face 0.47 of width, mpeg4 164 kb/s | 0.736 [0.720, 0.772] | 0.519 | 0.735 | 0.719 | 0.899 [0.855, 0.942] | 0.824 |
| celebdfpp_IP_LAP | square 256x256, face 0.49 of width, h264 120 kb/s | 0.803 [0.791, 0.839] | 0.522 | 0.797 | 0.752 | 0.802 [0.745, 0.892] | 0.656 |
| celebdfpp_InSwapper | full frame, h264 1942 kb/s | 0.585 [0.579, 0.609] | 0.511 | 0.585 | 0.577 | 0.543 [0.456, 0.618] | 0.475 |
| celebdfpp_LIA | square 256x256, face 0.49 of width, h264 76 kb/s | 0.841 [0.827, 0.876] | 0.516 | 0.831 | 0.783 | 0.922 [0.897, 0.956] | 0.832 |
| celebdfpp_LivePortrait | full frame, h264 194 kb/s | 0.716 [0.710, 0.753] | 0.521 | 0.683 | 0.611 | 0.716 [0.643, 0.801] | 0.738 |
| celebdfpp_MCNET | square 256x256, face 0.48 of width, h264 73 kb/s | 0.800 [0.788, 0.834] | 0.516 | 0.791 | 0.740 | 0.912 [0.868, 0.951] | 0.859 |
| celebdfpp_MobileFaceSwap | full frame, mpeg4 807 kb/s | 0.528 [0.521, 0.548] | 0.519 | 0.516 | 0.506 | 0.607 [0.534, 0.692] | 0.527 |
| celebdfpp_Real3DPortrait | square 512x512, face 0.49 of width, h264 170 kb/s | 0.867 [0.857, 0.898] | 0.526 | 0.865 | 0.808 | 0.918 [0.896, 0.980] | 0.895 |
| celebdfpp_SadTalker | full frame, h264 59 kb/s | 0.859 [0.852, 0.890] | 0.517 | 0.851 | 0.733 | 0.838 [0.788, 0.913] | 0.706 |
| celebdfpp_SimSwap | full frame, h264 399 kb/s | 0.645 [0.645, 0.678] | 0.513 | 0.613 | 0.580 | 0.646 [0.576, 0.736] | 0.594 |
| celebdfpp_TPSMM | square 256x256, face 0.47 of width, h264 71 kb/s | 0.797 [0.784, 0.832] | 0.517 | 0.784 | 0.736 | 0.869 [0.791, 0.949] | 0.804 |
| celebdfpp_UniFace | full frame, h264 2143 kb/s | 0.581 [0.574, 0.605] | 0.522 | 0.577 | 0.562 | 0.596 [0.508, 0.687] | 0.602 |
| df40_pixart | resize to 1024, png (approx.) | 0.621 [0.631, 0.655] | 0.516 | 0.624 | 0.565 | 0.985 [0.982, 0.990] | 0.949 |
| df40_sd2.1 | resize to 512, png (approx.) | 0.643 [0.655, 0.678] | 0.524 | 0.644 | 0.570 | 0.988 [0.985, 0.992] | 0.973 |
| df40_e4e_q90 | resize to 1024, jpg Q90 (approx.) | 0.704 [0.715, 0.738] | 0.511 | 0.694 | 0.557 | 0.995 [0.995, 0.997] | 0.973 |
| df40_e4e_q75 | resize to 1024, jpg Q75 (approx.) | 0.836 [0.844, 0.862] | 0.517 | 0.797 | 0.607 | 0.995 [0.994, 0.997] | 0.973 |
| df40_heygen | resize to 256, png (approx.) | 0.879 [0.839, 0.947] | 0.518 | 0.883 | 0.831 | 0.890 [0.834, 0.946] | 0.886 |
| df40_MidJourney | resize to 1024, png (approx.) | 0.974 [0.970, 0.982] | 0.519 | 0.974 | 0.894 | 0.988 [0.986, 0.993] | 0.960 |
| df40_CollabDiff | resize to 512, png (approx.) | 0.801 [0.804, 0.837] | 0.527 | 0.800 | 0.617 | 0.998 [0.996, 0.999] | 0.981 |
| df40_styleclip_q90 | resize to 1024, jpg Q90 (approx.) | 0.767 [0.768, 0.801] | 0.518 | 0.770 | 0.587 | 0.999 [0.999, 1.000] | 0.989 |
| df40_styleclip_q75 | resize to 1024, jpg Q75 (approx.) | 0.752 [0.756, 0.789] | 0.536 | 0.746 | 0.577 | 0.999 [0.999, 1.000] | 0.989 |
| df40_whichfaceisreal | resize to 1024, png (approx.) | 0.967 [0.961, 0.975] | 0.530 | 0.967 | 0.879 | 0.862 [0.857, 0.887] | 0.780 |
