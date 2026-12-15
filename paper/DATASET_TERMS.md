# Dataset terms and the GenD DFDC check

Checked 2026-12-05 from official pages only. Quotes are short excerpts. "Not read" means the page could not be opened, so nothing about it is assumed.

## 1. GenD's DFDC split (draft [TO DO] 1): resolved, comparison removed

- **Source.** GenD (Yermakov et al., arXiv 2508.06248, v1 to v3), read in full up to §4.6.
- **What GenD tested on.** Table 1 lists DFDC with 2,500 real and 2,500 fake test videos, minus 185 and 111 videos missing in the authors' copy. Scores are video-level AUROC over 32 frames per video. The paper names no split, but 5,000 test videos does not match our set.
- **GenD's DFDC number.** 87.1 in the main Table 2 of v2 and v3; 87.0 in v1, where the method is called LNCLIP-DF. The 86.4 in Table 4 is GenD reproduced, a different figure.
- **Our set.** 2,238 videos from DFDC *training* parts 00–04. The two are not the same data.
- **Action.** The [TO DO] box with ".882 vs .871" is removed. §3.1 now states that our DFDC numbers are not comparable with published DFDC results such as GenD's. No comparison with GenD's DFDC score remains in the draft. The Celeb-DF reproduction (.940 vs published .960) stays: GenD's Celeb-DF v2 test set has 178 real and 340 fake videos, the official test list, which is the list we use.

## 2. Dataset terms (draft [TO DO] 2)

| Dataset | Terms | Commercial use | Derived data (crops, features, predictions) | Frames in figures | Citation required | Source read |
|---|---|---|---|---|---|---|
| FF++ | FaceForensics Terms of Use (custom) | No: "only for non-commercial research and educational purposes" | not stated | not stated | FF++ ICCV 2019 | faceforensics_tos.pdf (linked from github.com/ondyari/FaceForensics) |
| DFD | Same FaceForensics Terms of Use (distributed in the same download) | No (same terms) | not stated | not stated | the Google/Jigsaw DFD entry given in the ToS PDF | same PDF; Google blog says "free to the research community" |
| Celeb-DF v2 | "Terms to use Celeb-DF" (custom, signed form) | No: "for non-commercial research purposes only" | **Forbidden**: "not to further copy, publish or distribute any portion ... or any derived data" | not stated; "any portion" may not be published | Li et al., CVPR 2020 | Google form linked from github.com/yuezunli/celeb-deepfakeforensics |
| Celeb-DF++ | Repo README: CC BY-NC 4.0, "academic research use only"; dataset form "Terms to use Celeb-DF++" **not read** (page did not render) | No | not stated in README; form not read | not stated | Celeb-DF++ (arXiv 2507.18015) and Celeb-DF | github.com/OUC-VAS/Celeb-DF-PP |
| DFDC | Kaggle competition rules; these refer to deepfakedetectionchallenge.ai/license, which now redirects to ai.meta.com (**not read**) | not stated in the rules read | Rules: "not to transmit, duplicate, publish, redistribute" the Competition Data | not stated | DFDC paper (arXiv 2006.07397) | kaggle.com/competitions/deepfake-detection-challenge/rules; ai.meta.com/datasets/dfdc |
| WildDeepfake | Custom terms-of-use form | No: "for non-commercial research purposes only" | **Forbidden**: "...or any derived data from the dataset for any purpose" | Only with faces obscured: "Key facial features are obscured in all visual materials, including papers" | Zi et al., ACM MM 2020 | github.com/OpenTAI/wild-deepfake and its Google form |
| DF40 | CC BY-NC 4.0 (paper App. A.6.1: "maintained under the Creative Commons NonCommercial license") | No (NC) | CC BY-NC permits sharing adaptations non-commercially with attribution; the access form (Google form in App. A.6.2) was not read | same as previous column | DF40, NeurIPS 2024 | arxiv.org/html/2406.13495v2, App. A.6 (GitHub repo now 404) |
| DeepSpeak v2 | "deepspeak-v2-0-license" on Hugging Face; text behind the gate, **not read** | Academic use free; "Licensing may be provided for a fee to non-academic institutions" | not stated in public text | not stated | arXiv 2408.05366 | huggingface.co/datasets/faridlab/deepspeak_v2 |
| DFDCP | **Not checked** (not on the list) | | | | DFDC preview, arXiv 1910.08854 | obtained through DeepfakeBench |
| DeepfakeBench weights | CC BY-NC 4.0 | No | weights not redistributed by us | n/a | DeepfakeBench | (earlier phases) |

## 3. Consequences for the paper

- **The paper shows no dataset frames.** Figures 1–2 are diagrams, so the figure rules for WildDeepfake and Celeb-DF are not triggered.
- **The release statement was wrong.** The draft promised to release per-crop and per-video predictions, probe feature matrices and identity manifests. Under the Celeb-DF and WildDeepfake terms these are derived data that may not be published, and for DFDC the rules forbid redistribution of the data. The new text releases:
  - scripts;
  - per-set result tables;
  - lists of file names;
  - our FF++-trained checkpoints, for non-commercial research.

  Predictions and features are shared only with researchers who have accepted the dataset's terms. Whether per-set aggregate numbers count as "derived data" is not defined in either agreement. Every deepfake paper publishes per-set AUROCs, and we do the same.
- **Our checkpoints are trained only on FF++.** The FF++ ToS has no clause on trained models, and we release them for non-commercial research.

## 4. Still open (cannot be done from here)

- The DeepSpeak v2 licence text sits behind the Hugging Face gate. Read it while logged in to the account that accepted it.
- The Celeb-DF++ terms form (wj.qq.com) did not render. Read it in a browser.
- The DFDC licence page (deepfakedetectionchallenge.ai/license) is offline. An archived copy may exist on web.archive.org; it was not opened without the authors' go-ahead.
- DFDCP's terms were not checked.
- None of this is legal advice. If the paper or release is institutional, the supervisor or institution should confirm.
