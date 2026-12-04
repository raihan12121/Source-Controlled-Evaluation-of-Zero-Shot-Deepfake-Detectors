"""Source provenance of every evaluation crop (Phase 1 of paper/AUDIT_draft_v4.md, item 1.1).

The original manifests give each crop a `video_id` (the unit the paper's AUROC averages over) and a `source_video_id`.
For the 18 DF40 sets that share the 2,000 Celeb-DF real crops, those ids are inconsistent: the same real crop belongs to one of
814 Celeb-DF videos in the face-swap / reenactment manifests but is its own "video" in the synthesis and editing manifests,
and DF40 fakes derived from Celeb-DF carry no link to the Celeb-DF video or identity they came from.

This module derives three columns from the file names, without changing the manifests:
  eval_unit   the unit the AUROC is computed over (= the manifest `video_id`, unchanged, so point estimates match the paper)
  boot_unit   the independent sampling unit for bootstraps: the true source video (Celeb-DF video for shared reals and for
              fakes generated from a Celeb-DF video; otherwise the manifest source video)
  cv_group    the grouping for cross-validated probes: the Celeb-DF identity where it can be read from the name, so that no
              person appears in both the training and the test folds; otherwise the source video
Names that carry no source (e.g. DF40 e4e "Celeb-real_inversions__00005", MidJourney hashes) fall back to one unit per image;
`provenance_known` is False for them.
"""
import re

import pandas as pd

_SHARED_REAL = re.compile(r"_real_cdf/Celeb__id(\d+)_(\d{4})__")
_SHARED_YT = re.compile(r"_real_cdf/YT__(\d+)__")
_FROM_YT = re.compile(r"/fake/(?:Fake_from_)?You[Tt]ube-real_(\d+)__")   # generated from a Celeb-DF YouTube-real video
_FROM_CDF =re.compile(r"Celeb-real_id(\d+)_(\d{4})")          # Fake_from_Celeb-real_id27_0009__..., Celeb-real_id27_0007__...
_SWAP = re.compile(r"/fake/id(\d+)_(?:id\d+_)?(\d{4})__")      # id1_id3_0006__537.png (target id1, video 0006); id1_0005_... (wav2lip)
_TALK = re.compile(r"/fake/id(\d+)_")
# DFD: in two-person scenes the same recording is filed under both actors (identical real crops, Phase 2 hash check, scripts/81).
# Those actors are merged into one group, and their copies of the two scenes into one bootstrap unit.
DFD_SHARED_ACTORS = {"02": "01", "13": "12", "17": "16", "21": "20", "23": "22", "27": "03", "15": "14",
                     "01": "01", "12": "12", "16": "16", "20": "20", "22": "22", "03": "03", "14": "14"}
DFD_SHARED_SCENES = {"walking_down_indoor_hall_disgust", "walking_and_outside_surprised"}
_SWAP2 = re.compile(r"/fake/id(\d+)_id(\d+)_(\d{4})__")
# DF40 does not name its face-swap / reenactment fakes consistently. Phase 2 (scripts/81, PHASE2_RESULTS.md) compared every fake's CLIP
# feature with the Celeb-DF real crops of both named videos: FSGAN, FOMM, LIA and TPSM fakes look like the SECOND id's video (83-100%),
# SimSwap, BlendFace, FaceDancer and UniFace like the first (68-85%); InSwapper is mixed (59% second) and is grouped by the second.
DF40_SECOND_ID = {"fsgan", "fomm", "lia", "tpsm", "inswap"}                           # id1_80USSKwX0iU_50001_0003__059.png (sadtalker): identity only
_CDF_REAL = re.compile(r"Celeb-real_id(\d+)_(\d{4})")
_CDF_FAKE = re.compile(r"celebdf_id(\d+)")
_DFD = re.compile(r"dfd_(\d+)__")
# Celeb-DF++ fakes: Celeb-synthesis_<FaceSwap|FaceReenact|TalkingFace>_<method>_id30_id16_0008 or ..._id26_0000_test_...
# The first id and the 4-digit number name the Celeb-DF video the fake was made from. For reenactment the second id is the other
# person involved; it is not used, so a pair of identities can fall into different groups (stated in PHASE1_RESULTS.md).
_CDFPP_FAKE = re.compile(r"Celeb-synthesis_.*?_id(\d+)_(?:id\d+_)?(\d{4})")


def annotate(set_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Return df with eval_unit, boot_unit, cv_group, provenance_known (rows unchanged, same order)."""
    out = df.copy()
    src = out["source_video_id"].fillna(out["video_id"]).astype(str)
    eval_unit, boot, grp, known = [], [], [], []
    for path, vid, sv in zip(out["path"].astype(str), out["video_id"].astype(str), src):
        p = path.replace("\\", "/")
        b, g, k = sv, sv, True
        m = _SHARED_REAL.search(p)
        if m:
            b, g = f"cdf:id{m[1]}_{m[2]}", f"cdfid:{m[1]}"
        elif m := _SHARED_YT.search(p):                         # Celeb-DF YouTube-real videos: identity unknown, one group per video
            b = g = f"cdfyt:{m[1]}"
        elif set_name.startswith("df40") and (m := _FROM_CDF.search(p)):
            b, g = f"cdf:id{m[1]}_{m[2]}", f"cdfid:{m[1]}"
        elif set_name.startswith("df40") and (m := _FROM_YT.search(p)):
            b = g = f"cdfyt:{int(m[1]):05d}"
        elif set_name.startswith("df40") and (m := _SWAP2.search(p)) and set_name[5:] in DF40_SECOND_ID:
            b, g = vid, f"cdfid:{m[2]}"                           # fake looks like the second id's video (Phase 2 check)
        elif set_name.startswith("df40") and (m := _SWAP.search(p)):
            b, g = vid, f"cdfid:{m[1]}"
        elif set_name.startswith("df40") and (m := _TALK.search(p)):
            b, g = vid, f"cdfid:{m[1]}"
        elif set_name.startswith("celebdfpp") and ((m := _CDFPP_FAKE.search(sv)) or (m := _CDF_REAL.search(sv))):
            b, g = f"cdf:id{m[1]}_{m[2]}", f"cdfid:{m[1]}"     # Celeb-DF++: fake and real of one Celeb-DF video share a unit
        elif set_name == "celebdf" or set_name.startswith("celebdfpp"):
            if (m := _CDF_REAL.search(sv)) or (m := _CDF_REAL.search(p)):
                b, g = sv, f"cdfid:{m[1]}"
            elif m := _CDF_FAKE.search(sv):
                b, g = sv, f"cdfid:{m[1]}"
        elif set_name == "dfd" and (m := _DFD.search(sv)):
            act = DFD_SHARED_ACTORS.get(m[1], m[1])
            g = f"dfdactor:{act}"
            sc = re.search(r"dfd_\d+__(.+)$", sv)
            if sc and m[1] in DFD_SHARED_ACTORS and sc[1] in DFD_SHARED_SCENES:
                b = f"dfd_{act}__{sc[1]}"                           # one recording filed under two actors: one unit
        elif set_name in ("df40_e4e", "df40_MidJourney", "df40_whichfaceisreal", "df40_styleclip", "df40_CollabDiff") and "/fake/" in p:
            b, g, k = vid, vid, set_name != "df40_e4e"        # e4e fakes are inversions of Celeb-DF frames, source not in the name
        eval_unit.append(vid); boot.append(b); grp.append(g); known.append(k)
    out["eval_unit"], out["boot_unit"], out["cv_group"], out["provenance_known"] = eval_unit, boot, grp, known
    return out


def load(set_name: str) -> pd.DataFrame:
    df = pd.read_csv(f"data/manifests/eval_{set_name}.csv", dtype={"video_id": str, "source_video_id": str, "label": int})
    return annotate(set_name, df)
