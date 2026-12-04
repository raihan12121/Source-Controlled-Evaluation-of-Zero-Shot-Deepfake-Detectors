# Phase 2 results: datasets and provenance

Date: 2026-12-03. This document follows the Phase 2 plan in `paper/AUDIT_draft_v4.md`, Section D. The manuscript has **not** been edited. No manifest or data file was changed; new outputs are in `outputs/tables/phase2/`.

## 1. What was built

| item | file | what it does |
|---|---|---|
| 2.1 provenance table | `scripts/80_provenance_table.py` → `phase2/provenance_table.md`, `provenance_table.csv` | One row per set (30 test sets, 2 FF++ references, Celeb-DF++): raw source, official split, units, source units, identities, real–fake source overlap, native size and source format per class, FF++-train identity overlap. |
| 2.4 stored format | same script → `phase2/stored_format.csv` | For 40 crops per class and set: PNG chunk layout, zlib level, file size, and whether OpenCV's default writer reproduces the file byte for byte. |
| 2.2 shared reals | `scripts/81_shared_reals.py` → `phase2/shared_reals.md`, `exact_dups.csv`, `name_overlap.csv`, `clip_nn.csv`, `arcface_overlap.csv` | Four levels: identical files and pixels (151,367 crops), Celeb-DF video names, CLIP near-duplicates with calibration, ArcFace same-person matches (one crop per unit, 150 per set). |
| provenance fixes | `src/saneclip/provenance.py` | DF40 fake identity convention per method, and DFD recordings filed under two actors (Section 4). |

The descriptive columns that need the dataset papers (codec history of the raw data, what each generator was given, licence and access) are in the CSV as **"needs documentation"**. They were not filled in from memory.

## 2. Findings that change the paper

### 2.1 The DFDC test set is DFDC training data
All 2,238 DFDC videos come from `dfdc_train_part_00` to `_04` (254 / 312 / 565 / 584 / 523 videos). The paper calls it a test set and does not say this.
- Our detectors are trained on FF++, so DFDC training data is still unseen by them. It is valid as a cross-dataset test, but it must be stated.
- It affects the reproduction claim "DFDC .882, published GenD .871". The comparison is like for like only if GenD reported on the same split. **This needs checking against the GenD paper**; I have not assumed which split it used.

### 2.2 Celeb-DF, Celeb-DF++ and the 18 DF40 sets share most of their real videos
| A | B | real videos in A | in B | shared |
|---|---|---|---|---|
| Celeb-DF test | DF40 shared Celeb-DF reals | 176 | 814 | 163 |
| Celeb-DF test | Celeb-DF++ reals | 176 | 173 | 173 |
| DF40 shared reals | Celeb-DF++ reals | 814 | 173 | 161 |
| Celeb-DF test | source videos of DF40 face-swap/reenactment fakes | 176 | 323 | 62 |

- **Celeb-DF++ adds no new real data.** 340 of its real crops are byte-identical to Celeb-DF crops.
- **Celeb-DF and the 18 DF40 sets do not just share a source dataset; 163 of 176 Celeb-DF test videos are among the DF40 reals.**
- These sets already form one cluster (`celebdf_pool`), so the cluster bootstrap is unaffected. But "30 test sets" overstates the evidence: 19 of the 30 sets plus Celeb-DF++ rest on largely the same ~800 Celeb-DF real videos.

### 2.3 No storage artefact between classes (audit item D2 resolved)
- **Every crop of every set and class was written by the same encoder.** All are 224×224 PNG in the same chunk layout and zlib level. Re-encoding the decoded pixels with OpenCV's default writer reproduces 40/40 sampled files per class and set byte for byte.
- **So the probe's file-size feature measures how compressible the pixels are, not how the file was stored.** Dropping it changes the all-feature probe by 0.007 on average over 53 sets (largest: DiT, 0.054), which agrees.
- **The real format differences are in the sources, before cropping.** They are visible in the pixels and are a genuine source difference:

| set | real source | fake source |
|---|---|---|
| CollabDiff | 178×218 JPEG | 512×512 PNG |
| StyleCLIP | 178×218 JPEG | 1024×1024 JPEG |
| MidJourney | 256×256 JPEG | 1024×1024 PNG |
| WhichFaceIsReal | 1024×1024 JPEG | 1024×1024 PNG |
| e4e | 256×256 PNG | 1024×1024 JPEG |
| PixArt | 256×256 PNG | 1024×1024 PNG |
| SD 2.1 | 256×256 PNG | 512×512 PNG |
| HeyGen | 512×512 PNG | 256×256 PNG |

### 2.4 Shared images and people outside the known cluster
- **Identical images.**
  - No image appears in both classes of any set.
  - CollabDiff and StyleCLIP share 7 identical real images, which supports their `celeba_like` cluster.
  - Five DF40 fake images (all of Celeb-DF identity 28) appear under two or three methods (SimSwap/UniFace/BlendFace/Wav2Lip). They are probably frames where the generator returned the input unchanged. This is a small DF40 packaging defect.
- **DFD.**
  - 12 pairs of "real videos" (24 of 363) are the same recording filed under two actors. These are two-person scenes, `walking_down_indoor_hall_disgust` and `walking_and_outside_surprised`.
  - DFD has only 21 distinct real people behind 363 real videos.
- **DFDC and DFDCP share people, not images.** In ArcFace, 14% of sampled DFDC reals match a DFDCP person, and 8% the other way. No file or pixel is shared.
- **DeepFaceLab (DF40) reals share people with WildDeepfake** (20% of sampled reals), and to a small degree with StyleCLIP, Celeb-DF and Celeb-DF++ (6–8%). These look like celebrity footage.
- **People recur inside sets.** The share of a set's reals whose person appears in another video of the same set is:
  - DFDCP 1.00, DFDC 0.97, DFD 0.97, DeepSpeak 0.93, WildDeepfake 0.80;
  - DeepFaceLab 0.49, Celeb-DF 0.47;
  - FF++ test 0.05;
  - CollabDiff, StyleCLIP, MidJourney, WhichFaceIsReal and HeyGen about 0.
- **No test set shares people with FF++ training** (from script 59; unchanged).
- **CLIP near-duplicate check:** it confirms the above. Calibration shows that in DFDC, DFD and DeepSpeak, frames of different videos of the same actor already reach CLIP cosine ≥ 0.95. There, CLIP measures "same person and room", so the hash and ArcFace checks decide.

## 3. Counts (item 2.3): one number each

| quantity | value | basis |
|---|---|---|
| test sets | **30** | Celeb-DF, DFDCP, DFDC, DFD, WildDeepfake, DeepSpeak and 24 DF40 methods |
| in-domain references | **2** | FF++ test (4 methods), FF++ FaceShifter, sharing the same 131 real videos |
| further sets | Celeb-DF++ (21 generator sets, Section 5.8), FFHQ reconstruction benchmark (2 versions, Section 6) | |
| independent real-image sources among the 30 | **11** | no shared images or videos across these clusters |
| the same, counting people | **10** | merge DFDC and DFDCP (shared actors) |

The 11 sources are:
1. Celeb-DF pool (Celeb-DF and 18 DF40 sets; Celeb-DF++ also belongs here);
2. CelebA-like (CollabDiff, StyleCLIP);
3. DFDCP;
4. DFDC;
5. DFD;
6. WildDeepfake;
7. DeepSpeak;
8. DF40 DeepFaceLab;
9. DF40 HeyGen;
10. DF40 MidJourney;
11. DF40 WhichFaceIsReal.

**Recommendation:** state "30 test sets from 11 independent real-image sources (10 if DFDC and DFDCP, which share actors, are merged)". Replace "at most 13" in Section 9 with that sentence. The DeepFaceLab–WildDeepfake person overlap (20%) is partial and does not justify a merge, but mention it.

Counts that the paper must correct (most already listed in Phase 1):
- DFDC: 2,238 videos, not 2,267.
- DFDCP: 654 videos (230 real, 424 fake), all from the official DFDCP test split. Correct.
- Celeb-DF++: 173 real and 797 fake videos, not 178 / 840.
- DF40 MidJourney: 630 fake images, from a selection of 635.

## 4. Two provenance errors found and fixed (they affected Phase 1)

1. **DF40 does not name face-swap and reenactment fakes consistently.**
   - **Check:** files are named `idA_idB_vvvv`. I compared every fake's CLIP feature with the Celeb-DF real crops of video `idA_vvvv` and of video `idB_vvvv`.

     | method | fakes closer to the first-ID video | closer to the second-ID video |
     |---|---|---|
     | FSGAN | 233 | 1,468 |
     | FOMM | 126 | 1,574 |
     | LIA | 14 | 1,642 |
     | TPSM | 0 | 1,681 |
     | InSwapper | 662 | 960 |
     | SimSwap | 1,355 | 337 |
     | BlendFace | 1,286 | 391 |
     | FaceDancer | 1,146 | 530 |
     | UniFace | 1,454 | 263 |

   - **What was wrong:** the provenance module used the first ID for every method. In the grouped probes (v2), FSGAN, FOMM, LIA, TPSM and InSwapper fakes were therefore grouped with the wrong person.
   - **Fix:** group by the second ID for those five. InSwapper's 59% is weak, so that choice is uncertain.
   - **Why not link both IDs:** that would merge the 59 identities into 8 groups, one with 30 identities, which makes 5-fold grouped CV unusable.
   - **Not affected:** the bootstrap units, which are the fake videos themselves.
2. **DFD recordings filed under two actors** (actors 01–02, 12–13, 16–17, 20–21, 22–23, 03–27 and 14–15).
   - **Fix:** each pair is now one CV group, and both scenes of each pair form one bootstrap unit.
   - **Over-merge:** for 03–27 and 14–15 only one of the two scenes was found identical, so two units are merged more than strictly needed. This errs on the conservative side.

**Effect.**
- **Probe values:**

  | set | before | after |
  |---|---|---|
  | FSGAN | 0.688 | 0.666 |
  | FOMM | 0.962 | 0.952 |
  | LIA | 0.868 | 0.823 |
  | TPSM | 0.950 | 0.931 |
  | InSwapper | 0.732 | 0.752 |
  | DFD | 0.575 | 0.578 |

  No set changes between clean and leaky.
- **Phase 1 bootstrap (73) and injection intervals (76)** were rerun. The intervals move by a few hundredths.
- **The Holm count of head-to-head pairs with the Table 1 leak went from 2 to 5.** Several p-values sit at the 1/B floor, so the count is not stable at B = 2000. `PHASE1_RESULTS.md` is updated and says so.
- **Not rerun:** the matched re-scoring (77) and Celeb-DF++ (78).
  - 78 is unaffected.
  - 77's clean/leaky labels are unchanged; only DFD's bootstrap units changed slightly.
- **Old outputs** are in `outputs/tables/phase1/before_phase2_fix/` and `leak_probes_v2_before_df40_idfix.csv`.

## 5. Manuscript corrections from Phase 2 (not applied)

| location | current | corrected |
|---|---|---|
| Section 3, test sets | "DFDC (2,267 videos)" | "DFDC (2,238 videos from the public training parts 00–04)"; check GenD's split before comparing with .871 |
| Section 3 / 5.7 / 9 | "11 independent real-image sources" / "at most 13" | "11 independent real-image sources (10 counting shared DFDC/DFDCP actors)"; say that Celeb-DF and the 18 DF40 sets share 163 of Celeb-DF's 176 test videos |
| Section 4 | real vs fake resolution only | add the source-format table of §2.3 (JPEG vs PNG per class); state that all crops are stored with one encoder |
| Section 4 / Table 1 | file size in the compression features | keep, but state that storage is identical across classes, so file size reflects pixel compressibility |
| Section 5.8 | "its real videos are the Celeb-DF reals" | correct; add that they are 173 of Celeb-DF's 176 test videos (byte-identical crops) |
| Data section | no provenance table | add the provenance table (compact version of `phase2/provenance_table.md`, sections A–B) |
| Limitations | — | DFD: 21 people, 12 recordings filed twice; DF40: inconsistent fake naming and 5 duplicated fakes; DFDC/DFDCP and DeepFaceLab/WildDeepfake share people |

## 6. Still open

- **Fill the descriptive columns from the dataset papers:** raw codec history, generator input and licence/access for each set.
- **Identity grouping in WildDeepfake and DeepSpeak.** People recur across videos (80% and 93%), but the grouped probe uses videos as groups. DeepSpeak's annotation files may contain participant IDs; WildDeepfake would need ArcFace clustering. This could lower their v2 probe values, as it did for Celeb-DF-derived sets.
- **Rerun the head-to-head analysis with B ≥ 10,000**, so that the Holm count is stable.
- **Check GenD's DFDC evaluation split.**
