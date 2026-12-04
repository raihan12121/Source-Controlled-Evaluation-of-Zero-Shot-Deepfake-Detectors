# Provenance table (Phase 2.1 / 2.4)

Computed by scripts/80_provenance_table.py from the manifests, source lists and stored files. Native size = source frame or image before cropping (manifest orig_w x orig_h, median). Source format = manifest `compression` field. Every crop is stored as a 224x224 PNG; the stored-format columns test whether the encoder differs by class (sample of 40 crops per class). Columns that need the dataset papers are in the CSV as 'needs documentation'.

## A. Sources and units

| set | role | family | cluster | official split used | real units (crops) | fake units (crops) | real / fake source units | real / fake identities | fake sources also real | fake identities also real |
|---|---|---|---|---|---|---|---|---|---|---|
| ffpp_test | in-domain reference | mixed (FF++ 4 methods) | ffpp | list split: test (653) | 131 (4093) | 522 (16382) | 131 / 132 | 131 / 132 | 131/132 | 131/132 |
| ffpp_faceshifter | in-domain reference | face-swap | ffpp | list split: test (261) | 131 (4093) | 130 (4114) | 131 / 130 | 131 / 130 | 130/130 | 130/130 |
| celebdf | test set (30) | face-swap | celebdf_pool | list split: test (515) | 176 (5418) | 339 (10677) | 176 / 52 | 120 / 52 | 0/52 | 49/52 |
| dfdcp | test set (30) | face-swap | dfdcp | dataset.json set: test (654) | 230 (5901) | 424 (11321) | 85 / 43 | 85 / 43 | 41/43 | 41/43 |
| dfdc | test set (30) | face-swap | dfdc | DFDC TRAINING data: dfdc_train_part_00 (254), dfdc_train_part_01 (312), dfdc_train_part_02 (565), dfdc_train_part_03 (584), dfdc_train_part_04 (523) | 815 (25654) | 1423 (44925) | 815 / 814 | 815 / 814 | 814/814 | 814/814 |
| dfd | test set (30) | face-swap | dfd | manifest split: test (3431) | 363 (10757) | 3068 (96619) | 349 / 345 | 21 / 21 | 345/345 | 21/21 |
| wild | test set (30) | wild | wild | manifest split: test (174) | 93 (3370) | 81 (3398) | 93 / 81 | 93 / 81 | 0/81 | 0/81 |
| deepspeak | test set (30) | wild | deepspeak | manifest split: test (1200) | 600 (4780) | 600 (4796) | 600 / 446 | 600 / 446 | 149/446 | 149/446 |
| df40_CollabDiff | test set (30) | editing | celeba_like | DF40 test release | 1000 (1000) | 1000 (1000) | 1000 / 1000 | 1000 / 1000 | 0/1000 | 0/1000 |
| df40_DiT | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 787 | 334 / 329 | 725/787 | 308/329 |
| df40_MidJourney | test set (30) | synthesis | df40_MidJourney | DF40 test release | 1000 (1000) | 630 (630) | 1000 / 630 | 1000 / 630 | 0/630 | 0/630 |
| df40_StyleGANXL | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 790 | 334 / 327 | 725/790 | 303/327 |
| df40_deepfacelab | test set (30) | face-swap | df40_deepfacelab | DF40 test release | 49 (1547) | 99 (2000) | 49 / 99 | 49 / 99 | 0/99 | 0/99 |
| df40_heygen | test set (30) | reenact | df40_heygen | DF40 test release | 50 (2000) | 51 (1605) | 50 / 51 | 50 / 51 | 0/51 | 0/51 |
| df40_pixart | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 713 | 334 / 215 | 652/713 | 201/215 |
| df40_sadtalker | test set (30) | reenact | celebdf_pool | DF40 test release | 814 (2000) | 629 (2000) | 814 / 629 | 334 / 55 | 0/629 | 55/55 |
| df40_sd2.1 | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 730 | 334 / 229 | 668/730 | 213/229 |
| df40_simswap | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 614 (2000) | 814 / 614 | 334 / 55 | 0/614 | 55/55 |
| df40_styleclip | test set (30) | editing | celeba_like | DF40 test release | 1000 (1000) | 2000 (2000) | 1000 / 2000 | 1000 / 2000 | 0/2000 | 0/2000 |
| df40_whichfaceisreal | test set (30) | synthesis | df40_whichfaceisreal | DF40 test release | 1000 (1000) | 1001 (1001) | 1000 / 1001 | 1000 / 1001 | 0/1001 | 0/1001 |
| df40_SiT | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 821 | 334 / 346 | 752/821 | 322/346 |
| df40_StyleGAN3 | test set (30) | synthesis | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 805 | 334 / 334 | 740/805 | 312/334 |
| df40_e4e | test set (30) | editing | celebdf_pool | DF40 test release | 2000 (2000) | 2000 (2000) | 814 / 2000 | 334 / 2000 | 0/2000 | 0/2000 |
| df40_blendface | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 612 (2000) | 814 / 612 | 334 / 55 | 0/612 | 55/55 |
| df40_facedancer | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 618 (2000) | 814 / 618 | 334 / 55 | 0/618 | 55/55 |
| df40_fsgan | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 595 (2000) | 814 / 595 | 334 / 55 | 0/595 | 55/55 |
| df40_inswap | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 421 (2000) | 814 / 421 | 334 / 54 | 0/421 | 54/54 |
| df40_uniface | test set (30) | face-swap | celebdf_pool | DF40 test release | 814 (2000) | 602 (2000) | 814 / 602 | 334 / 54 | 0/602 | 54/54 |
| df40_fomm | test set (30) | reenact | celebdf_pool | DF40 test release | 814 (2000) | 618 (2000) | 814 / 618 | 334 / 55 | 0/618 | 55/55 |
| df40_lia | test set (30) | reenact | celebdf_pool | DF40 test release | 814 (2000) | 621 (2000) | 814 / 621 | 334 / 54 | 0/621 | 54/54 |
| df40_tpsm | test set (30) | reenact | celebdf_pool | DF40 test release | 814 (2000) | 622 (2000) | 814 / 622 | 334 / 55 | 0/622 | 55/55 |
| df40_wav2lip | test set (30) | reenact | celebdf_pool | DF40 test release | 814 (2000) | 637 (2000) | 814 / 637 | 334 / 55 | 0/637 | 55/55 |
| celebdfpp | Section 5.8 (21 generator sets) | face-swap / reenact / talking | celebdf_pool | list split: test (970) | 173 (1351) | 797 (6068) | 173 / 267 | 118 / 58 | 48/267 | 50/58 |

## B. Resolution and format per class

| set | real native | fake native | real source format | fake source format | real face px | fake face px | stored: same PNG encoder both classes? | real / fake median KB |
|---|---|---|---|---|---|---|---|---|
| ffpp_test | 854x480 (586-1920 x 480-1080) | 832x480 (576-1920 x 480-1080) | c23 (4093) | c23 (16382) | 124.4 | 125.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 73.3 / 73.0 |
| ffpp_faceshifter | 854x480 (586-1920 x 480-1080) | 854x480 (586-1920 x 480-1080) | c23 (4093) | c23 (4114) | 124.4 | 126.1 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 73.0 / 75.7 |
| celebdf | 856x478 (348-962 x 420-500) | 850x500 (342-974 x 406-500) | unknown (5418) | unknown (10677) | 125.7 | 125.7 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 68.8 / 63.1 |
| dfdcp | 256x256 | 256x256 | png (5901) | png (11321) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 62.6 / 58.1 |
| dfdc | 1920x1080 (720-1920 x 720-1920) | 1920x1080 (720-1920 x 720-1920) | unknown (25654) | unknown (44925) | 143.2 | 144.7 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 62.1 / 64.3 |
| dfd | 1920x1080 | 1920x1080 | c23 (10757) | c23 (96619) | 166.9 | 165.2 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 73.6 / 74.9 |
| wild | 224x224 | 224x224 | png (3370) | png (3398) | 224.0 | 224.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 56.5 / 57.5 |
| deepspeak | 640x480 (640-1280 x 480-720) | 640x480 (512-1280 x 480-720) | h264 (4780) | h264 (4796) | 162.1 | 174.9 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 73.4 / 69.6 |
| df40_CollabDiff | 178x218 | 512x512 | jpg (1000) | png (1000) | 178.0 | 512.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 81.6 / 84.8 |
| df40_DiT | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 64.2 / 62.2 |
| df40_MidJourney | 256x256 | 1024x1024 | jpg (1000) | png (630) | 256.0 | 1024.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 90.4 / 86.7 |
| df40_StyleGANXL | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 65.5 / 64.0 |
| df40_deepfacelab | 256x256 | 256x256 | png (1547) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 67.7 / 61.6 |
| df40_heygen | 512x512 | 256x256 | png (2000) | png (1605) | 512.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 78.7 / 68.6 |
| df40_pixart | 256x256 | 1024x1024 | png (2000) | png (2000) | 256.0 | 1024.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 60.4 / 60.8 |
| df40_sadtalker | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 63.3 / 57.7 |
| df40_sd2.1 | 256x256 | 512x512 | png (2000) | png (2000) | 256.0 | 512.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 62.4 / 62.0 |
| df40_simswap | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 65.5 / 62.5 |
| df40_styleclip | 178x218 | 1024x1024 | jpg (1000) | jpg (2000) | 178.0 | 1024.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 84.1 / 78.0 |
| df40_whichfaceisreal | 1024x1024 | 1024x1024 | jpeg (1000) | png (1001) | 1024.0 | 1024.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 92.2 / 89.5 |
| df40_SiT | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 62.8 / 67.9 |
| df40_StyleGAN3 | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 63.7 / 64.6 |
| df40_e4e | 256x256 | 1024x1024 | png (2000) | jpg (2000) | 256.0 | 1024.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 60.5 / 62.8 |
| df40_blendface | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 61.6 / 64.7 |
| df40_facedancer | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 61.6 / 62.4 |
| df40_fsgan | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 61.2 / 62.6 |
| df40_inswap | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 64.5 / 62.5 |
| df40_uniface | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 64.1 / 70.0 |
| df40_fomm | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 62.3 / 50.2 |
| df40_lia | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 60.8 / 62.5 |
| df40_tpsm | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 63.3 / 57.4 |
| df40_wav2lip | 256x256 | 256x256 | png (2000) | png (2000) | 256.0 | 256.0 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 63.4 / 68.2 |
| celebdfpp | 856x478 (348-962 x 420-500) | 512x466 (256-956 x 208-512) | unknown (1351) | unknown (6068) | 125.7 | 128.1 | yes (layout IHDR-IDAT-IEND (40) / IHDR-IDAT-IEND (40); zlib 0 (40) / 0 (40); cv2-identical 40/40 / 40/40) | 64.7 / 58.3 |

## C. Raw sources

| set | real raw source | fake raw source | FF++-train identity share (cos >= 0.45) |
|---|---|---|---|
| ffpp_test | Datasets/FaceForensics++ dataset(C23)/FaceForensics++_C23 (131) | Datasets/FaceForensics++ dataset(C23)/FaceForensics++_C23 (522) | 0.137 (scripts/59 row 'ffpp_test (baseline)' (n = 131)) |
| ffpp_faceshifter | Datasets/FaceForensics++ dataset(C23)/FaceForensics++_C23 (131) | Datasets/FaceForensics++ dataset(C23)/FaceForensics++_C23 (130) | 0.137 (scripts/59 row 'ffpp_test (baseline)' (n = 131)) |
| celebdf | Datasets/Caleb DF (V2)/Celeb-real (107); Datasets/Caleb DF (V2)/YouTube-real (69) | Datasets/Caleb DF (V2)/Celeb-synthesis (339) | 0.0 (scripts/59 row 'celebdf' (n = 150)) |
| dfdcp | Datasets/deepfake-benchmark-dfdcp (pre-cropped) | Datasets/deepfake-benchmark-dfdcp (pre-cropped) | 0.0 (scripts/59 row 'dfdcp' (n = 149)) |
| dfdc | Datasets/DFDC/dfdc_train_part_02 (223); Datasets/DFDC/dfdc_train_part_03 (218); Datasets/DFDC/dfdc_train_part_04 (180); +2 more | Datasets/DFDC/dfdc_train_part_03 (366); Datasets/DFDC/dfdc_train_part_04 (343); Datasets/DFDC/dfdc_train_part_02 (342); +2 more | 0.0 (scripts/59 row 'dfdc' (n = 150)) |
| dfd | Datasets/DFD/DFD_original sequences (363) | Datasets/DFD/DFD_manipulated_sequences (3068) | 0.0 (scripts/59 row 'dfd' (n = 149)) |
| wild | Datasets/Wild deepfake/test (pre-cropped) | Datasets/Wild deepfake/test (pre-cropped) | 0.0 (scripts/59 row 'wild' (n = 91)) |
| deepspeak | DeepSpeak v2 remote archives (annotations in Datasets/DeepSpeak_v2) | DeepSpeak v2 remote archives (annotations in Datasets/DeepSpeak_v2) | 0.0 (scripts/59 row 'deepspeak' (n = 150)) |
| df40_CollabDiff | Datasets/DF40/DF40 test/CollabDiff (1000) | Datasets/DF40/DF40 test/CollabDiff (1000) | 0.007 (scripts/59 row 'df40 CollabDiff reals' (n = 150)) |
| df40_DiT | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/DiT (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_MidJourney | Datasets/DF40/DF40 test/MidJourney (1000) | Datasets/DF40/DF40 test/MidJourney (635) | 0.0 (scripts/59 row 'df40 MidJourney reals' (n = 150)) |
| df40_StyleGANXL | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/StyleGANXL (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_deepfacelab | Datasets/DF40/DF40 test/deepfacelab (1547) | Datasets/DF40/DF40 test/deepfacelab (2000) | 0.041 (scripts/59 row 'df40 deepfacelab reals' (n = 49)) |
| df40_heygen | Datasets/DF40/DF40 test/heygen (2000) | Datasets/DF40/DF40 test/heygen (1605) | 0.02 (scripts/59 row 'df40 heygen reals' (n = 50)) |
| df40_pixart | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/pixart (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_sadtalker | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/sadtalker (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_sd2.1 | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/sd2.1 (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_simswap | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/simswap (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_styleclip | Datasets/DF40/DF40 test/styleclip (1000) | Datasets/DF40/DF40 test/styleclip (2000) | nan (not measured) |
| df40_whichfaceisreal | Datasets/DF40/DF40 test/whichfaceisreal (1000) | Datasets/DF40/DF40 test/whichfaceisreal (1001) | nan (not measured) |
| df40_SiT | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/SiT (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_StyleGAN3 | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/StyleGAN3 (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_e4e | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/e4e (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_blendface | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/blendface (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_facedancer | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/facedancer (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_fsgan | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/fsgan (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_inswap | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/inswap (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_uniface | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/uniface (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_fomm | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/fomm (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_lia | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/lia (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_tpsm | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/tpsm (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| df40_wav2lip | Datasets/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2 (2000) | Datasets/DF40/DF40 test/wav2lip (2000) | 0.0 (scripts/59 row 'df40 shared Celeb-DF reals' (n = 150)) |
| celebdfpp | Datasets/Celeb-DF-v3/Celeb-real (106); Datasets/Celeb-DF-v3/YouTube-real (67) | Datasets/Celeb-DF-v3/Celeb-synthesis (797) | nan (not measured) |
