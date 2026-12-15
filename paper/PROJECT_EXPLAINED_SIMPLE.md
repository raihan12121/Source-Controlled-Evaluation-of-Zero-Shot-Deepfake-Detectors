# Our paper, explained simply

This explains the whole project in everyday language, so anyone on the team can understand it and explain it to others. Read it from top to bottom: each part builds on the one before.

The technical version is in `PROJECT_GUIDE.md`. Every number here comes from the paper (`draft_v5`).

---

## Part 1. The big picture, as a story

Imagine a school where students learn to spot **fake photos**.

- **The students** are computer programs called **deepfake detectors**. Their only job: look at a face and say "real" or "fake".
- **The textbook** they all study from is one dataset called **FaceForensics++ (FF++)**. Every student practises only on it.
- **The exams** are other datasets the students have never seen: Celeb-DF, DFDC, DF40 and so on. Researchers compare students by their exam scores.
- **The exam score** is called **AUROC**. It goes from 0.5 to 1.0:
  - 0.5 means pure guessing, like flipping a coin;
  - 1.0 means perfect, never wrong;
  - 0.70 is "fairly good"; 0.90 is "very good".

**The worry.** Suppose that in one exam all the real photos were printed on **glossy paper** and all the fake photos on **matte paper**. A lazy student could get full marks just by touching the paper, without ever looking at the face. The score would look great, but the student learned nothing about fakes.

In real datasets the "paper" is not literal. It is things like:
- picture size (real images small, fakes large);
- file type (real images saved as JPEG, fakes as PNG);
- sharpness, compression, colour.

We call these **low-level differences**: differences in *how the picture is stored*, not in *what the picture shows*.

**Our project asks:**
1. Do the exams have this "glossy vs matte paper" problem?
2. If yes, where does it come from: the way the dataset was put together, or the fake-making machine itself?
3. Do the students actually use these shortcuts?
4. If we take the shortcut away, does the ranking of students change? Is the "best student" still the best?

---

## Part 2. What we found, in one paragraph

Yes, most exams have shortcuts: in **24 out of 30 exams**, a very simple program that only looks at "paper" features can tell real from fake fairly well. Sometimes the shortcut comes from how the dataset was assembled (the "paper"), and sometimes from real traces left by the fake-making machine. The surprising part: when we **removed the shortcuts and re-tested every student**, scores changed by **less than 1 point on average**, and **the ranking of students stayed the same**. Students do react if we deliberately add such differences, and different types of students react in opposite ways. **Conclusion:** every exam should report how much shortcut it contains, but the shortcuts are not the reason some detectors rank higher than others.

---

## Part 3. How the project happened, step by step

1. **We built our own detector.** We trained our own "student", a model based on **CLIP**, a famous image-understanding model from OpenAI. We followed a recipe from a recent paper called **GenD**.
2. **We wrote a first draft (version 4).** It claimed "test sets leak and inflate scores".
3. **We audited our own draft in 8 phases**, like a strict teacher checking homework:

   | Phase | What we did, in simple words |
   |---|---|
   | 1 | Re-calculated every number and made the statistics stricter |
   | 2 | Wrote down where every real and fake image came from (its "birth certificate") |
   | 3 | Re-tested the other detectors the way their authors intended, to be fair to them |
   | 4 | Ran 6 new experiments (called E1–E6) to answer the open questions |
   | 5 | Decided exactly what the paper is allowed to claim, based on the evidence |
   | 6 | Checked every related paper and reference |
   | 7 | Recorded everything needed to repeat the work (settings, versions, file fingerprints) |
   | 8 | Rewrote the paper as version 5 |

4. **We double-checked Phases 1–4** and fixed four small reporting mistakes.
5. **We got it ready to submit:**
   - diagrams;
   - a two-column version in LaTeX, the format conferences use;
   - dataset licence checks;
   - verified references;
   - an ethics statement;
   - the author list.

**The audit changed our message.** The first draft said "the exams are cheating and the scores are fake". The evidence showed something more careful: "the exams contain shortcuts, but the shortcuts do not change which student is best". **Being honest about this is a strength of the paper.**

---

## Part 4. The datasets (the "textbook" and the "exams")

We used **10 datasets**. One is the textbook, eight are exams, and one is used to build special test pictures.

| Dataset | What it is, simply | What we used it for |
|---|---|---|
| **FaceForensics++ (FF++)** | YouTube videos of people, plus fakes made with 4 face-swapping methods | **The textbook.** Every detector learned from it. |
| **Celeb-DF v2** | Videos of celebrities, with high-quality face swaps | Exam (515 videos) |
| **DFDC** | Facebook's big deepfake challenge, with paid actors | Exam (2,238 videos) |
| **DFDCP** | An early, smaller "preview" version of DFDC | Exam (654 videos) |
| **DFD** | Google's deepfake videos made with actors | Exam (3,431 videos) |
| **WildDeepfake** | Fakes collected from the internet ("in the wild") | Exam (174 clips) |
| **DeepSpeak v2** | Talking-face videos where the mouth is faked to say new words | Exam (1,200 videos) |
| **DF40** | 40 different fake-making methods in one collection; we used **24** of them | 24 exams, one per method |
| **Celeb-DF++** | The *same* real videos as Celeb-DF, faked by **21** newer methods | A fair comparison: since the real videos are identical, any difference comes only from the fakes |
| **FFHQ** | High-quality photos of real faces | Used to build special test pictures for one experiment |

**So, "30 test sets" means:** Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, DeepSpeak and the 24 DF40 methods. Celeb-DF++ adds 21 more.

**An important discovery: the exams are not independent.** Many of them reuse the same real videos. 19 of the 30 exams, plus Celeb-DF++, use about 800 real videos taken from Celeb-DF. In total there are only **11 truly different sources** of real video. It's like 30 exams written by 11 teachers, some of whom copied each other's questions. So we treat the 11 sources as the real units when we do statistics.

---

## Part 5. The detectors (the "students")

We tested **24 detectors**. Think of them as two big groups of students.

### Group 1: the "CLIP" students (newer)
**CLIP** is a large model from OpenAI that learned from millions of images and captions, so it already understands pictures well. These detectors build on top of it:
- **Our 6 detectors.** They are all built on CLIP and differ in size and training recipe:
  - **ViT-L/14** is a bigger CLIP; **ViT-B/16** is a smaller one.
  - **A1** is the normal recipe.
  - **A2** also practises on "photocopied" real faces (explained in Part 6, experiment 12).
  - **A2f** is A2 with an extra fix.
- **Effort**, **Forensics Adapter** and **UnivFD** (two versions): other researchers' CLIP-based detectors.

### Group 2: the "CNN" students (older)
A **CNN** (convolutional neural network) is an older style of image model.
- **Xception**, a classic one.
- **12 detectors from DeepfakeBench**, a public collection: UCF, SRM, SPSL, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4 and Meso4-Inception. Many of them focus on fine details and frequencies.
- **SBI**, which is special: it learned by blending a face with a slightly changed copy of itself.

### How our own detector works (Figure 2 in the paper)
1. A face picture (224×224 pixels) goes into **CLIP**.
2. CLIP's millions of settings stay **frozen** (not changed). We only adjust small "LayerNorm" knobs, about **103,000** numbers out of hundreds of millions, plus a final yes/no layer. This keeps CLIP's general knowledge intact.
3. The output is turned into a probability of "fake".
4. Training: we show it real/fake pairs from the **same original video**, so the only difference between them is the fake part.

### Why the detectors matter to us
The detectors are **what we test**, not what we sell. We need many different kinds because:
- if all students react the same way, the effect is general;
- if CLIP students and CNN students react differently, that tells us something about how each kind thinks. That is exactly what we found.

Our own 6 detectors were needed because we can **retrain them** with changes (Part 6, experiments 11–13). With other people's finished detectors we can't do that.

---

## Part 6. All 13 experiments, explained simply

### Experiment 1: the "dumb robot" test (how much shortcut is in each exam?)
**Idea:** build a very simple program, our "dumb robot" (called the **probe**), that is **not allowed to understand faces**. It only measures 46 simple things about a picture:
- colours (how red, green, blue);
- sharpness (blurry or crisp);
- patterns of fine detail (the "frequency spectrum");
- compression marks (blocky JPEG squares) and file size;
- the border area around the face.

If the dumb robot can still tell real from fake, the exam has a **shortcut**.

**Fairness rule:** the same person must never appear in both the robot's practice and its test. Otherwise it could just memorise faces. This is called **grouping by identity**.

**Result:**
- The dumb robot scores **≥ 0.70 on 24 of 30 exams**, and **≥ 0.85 on 16**.
- Exams with little shortcut: Celeb-DF, DFDC, DFDCP, DFD, DF40 FSGAN and DF40 SadTalker.
- The fairness rule mattered: without it, some scores looked higher than they really were (SadTalker 0.82 → 0.67).

### Experiment 2: the "real-vs-real" test (where does the shortcut come from?)
This is **our most original idea**.

**Idea:** take **real** videos and save them exactly the way that exam's fakes were saved (same size, same video format, same quality). Nothing fake is added; only the "paper" changes. Then ask the dumb robot to tell the original real videos from the re-saved real videos.
- If it **can**, the shortcut comes from **how the dataset was saved**. We call that **construction leakage**.
- If it **can't**, the shortcut must come from the **fake-making machine** itself, which is real evidence of faking.

**Result:**
- In **13 Celeb-DF++ talking-face sets**, re-saving alone gives the robot **0.72–0.87**. The shortcut there is mostly **the paper**.
- In Celeb-DF++ **face-swap** sets, re-saving gives only **0.53–0.65**, so it's not the paper.
- In **5 DF40** image-generation and editing sets, the paper explains only **a quarter to two thirds**. The rest is genuine traces of the generator.

### Experiment 3: the fair-preprocessing check
Every detector got the same cut-out of the face. But some detectors were designed for a slightly different cut-out. So we also tested each one with its **own official cut-out**.

**Result:**
- They score a bit higher on Celeb-DF, about **+2.3 points**. SBI goes from 0.850 to 0.928, matching what its authors reported (0.929).
- The main conclusions don't change.

### Experiment 4: "smudge only one side" (do students use quality shortcuts?)
**Idea:** take 4 exams with little shortcut. Then:
- make **only the fakes** blurrier or more compressed; or
- make **only the reals** worse; or
- make **both** worse (the fair comparison, called the "symmetric control").

We tried several strengths (called **doses**), from light to heavy.

**Result:**
- Almost every student changes its answers, and more so at stronger doses.
- **The two groups react in opposite ways:**
  - our CLIP students think "lower quality = fake";
  - many CNN students think "JPEG compression = real". One of them (RECCE) lost up to **29.8 points** when only the fakes were compressed.
- Making both sides worse costs up to **11 points**, so part of the effect is just "bad pictures are harder".

### Experiment 5: "cover the background"
**Idea:** hide the area around the face (the background and edges), or show only the face, and see who suffers.

**Result:**
- Scores drop **2.9 points** on average.
- For the **13 older CNN students**, the drop is bigger on exams where the background carries more shortcut. They were partly **peeking at the background**.
- The CLIP students show no such pattern.

### Experiment 6: do rankings agree on easy-shortcut vs hard-shortcut exams?
**Idea:** split the exams into "high shortcut" and "low shortcut", rank the students on each, and compare the two rankings. A score of 1 means the rankings are identical.

**Result:**
- The rankings largely agree: **0.83** with all 24 students.
- With only one student per "family" (8 truly different students), agreement is only **0.45** with a wide range. We don't have enough truly different students to be sure about the exact order of the top ones.
- In head-to-head comparisons of 36 pairs, 6 pairs differ clearly. In all 6, Forensics Adapter or SBI does relatively better on low-shortcut exams.

### Experiment 7: "equal paper" copies of DF40
**Idea:** make copies of each DF40 exam where real and fake pictures are brought to the **same size and the same quality**, then re-test.

**Result:**
- The ranking of students hardly changes.
- Single scores can jump a lot. For example, UnivFD on MidJourney drops **34.7 points**. So one exam's score can depend on how the exam was built.

### Experiment 8: matched re-testing (the key experiment)
**Idea:** build a **fair version of each exam**. For every fake picture, find a real picture that looks **equally "fake" to the dumb robot**. Now the robot can't use the shortcut anymore. Re-test every student on these fair pairs. We also repeated this with the "same person never in both" rule.

**Result, and this is the most important number in the paper:**
- Scores changed by only **−0.84 points on average** (22 detectors), and the biggest change for any student was **1.55 points**.
- **The ranking stayed the same.**

In plain words: the shortcuts exist, but they are **not** why the best detectors are best.

### Experiment 9: does more shortcut mean higher scores?
**Idea:** instead of splitting exams into two groups, treat "amount of shortcut" as a number, and check whether scores rise as it rises, within similar kinds of fakes.

**Result:**
- Within the Celeb-DF++ talking-face sets, yes: more shortcut goes with higher scores.
- But we can't prove it is the *cause*. We report it as a **link**, not a cause.

### Experiment 10: the Celeb-DF++ fair comparison
**Idea:** all 21 sets share the same real videos, so only the fakes differ. This is the cleanest comparison we have.

**Result:**
- **Modern face swaps are still hard.** The best student reaches only **0.79**.
- On the high-shortcut sets, some students gain 13–16 points, while SBI loses about 16.

### Experiment 11: the "blindfold" test (nuisance erasure)
**Idea:** mathematically **remove** some information from our detector's view: who the person is, compression level and picture size. Then check whether it gets better.

**Control:** also remove a **random**, meaningless piece of information.

**Result:**
- Removing random information helps **just as much** as removing the "real" nuisances.
- So the blindfold has **no special effect**. A good lesson: always test against a meaningless control.

### Experiment 12: practising on "photocopies" (reconstruction negatives)
**Idea:** some researchers make extra practice fakes by passing **real** photos through an image "photocopier". The technical name is an **autoencoder**; it squeezes a picture and rebuilds it. The rebuilt photo looks real but carries the photocopier's marks. We trained with photocopies from **one** machine (SD-1.5), then tested on photocopies from **other** machines (SDXL, VQ).

**Result:**
- Practising on photocopies **helps on fully computer-generated images** (+4.5 to +10.3 points on DF40).
- But the students learned **that one machine's marks**, not fakes in general:
  - trained with SD-1.5 copies: **+7.0** on SD-1.5 copies, but **−5.7** on SDXL copies;
  - trained with VQ copies: **+19.3** on VQ copies, but worse on the others.

### Experiment 13: photocopies with the fine details fixed
**Idea:** a known difference between photocopies and real photos is in the **finest details** (high frequencies). We replaced the photocopy's finest details with the real photo's, then trained again.

**Result:**
- This difference explains only a small part of the gain.

> **Note:** experiments 11 and 13 were carried over from the first draft and have **not yet been re-checked** like the others. That's why we're deciding whether to verify them, move them to the supplement, or remove them.

---

## Part 7. The maths and statistics tools, explained simply

| Technique | What it means, simply | Why we used it |
|---|---|---|
| **AUROC** | The score from 0.5 (guessing) to 1.0 (perfect) | The standard way to score detectors |
| **Video-level score** | Average the "fake" probability over the frames of a video | Exams are about whole videos |
| **Cross-validation** | Split data into 5 parts; practise on 4, test on 1; rotate | Never test the robot on what it practised on |
| **Grouping by identity** | The same person never appears in both the practice and the test parts | Stops memorising faces |
| **Bootstrap** | Re-draw the data randomly thousands of times and recompute the result | Shows how much a result "wobbles"; gives the **[low, high]** ranges you see after numbers |
| **Two-stage (cluster) bootstrap** | First re-draw the 11 sources, then the videos inside them | Because exams share sources, as we found |
| **Confidence interval** [a, b] | The range where the true value probably lies (95% sure) | Honest uncertainty, not just one number |
| **Permutation test** | Shuffle the real/fake labels randomly and see what score pure luck gives | Checks that a score isn't luck |
| **Holm / Benjamini-Hochberg correction** | When you run many tests, some look significant by luck; these corrections raise the bar | Avoids false discoveries |
| **Rank correlation** (Spearman, Kendall) | How similar two rankings are, from −1 to 1 | To compare student rankings |
| **Propensity matching** | Pair each fake with a real that "looks equally fake" to the robot | Builds the fair exam in experiment 8 |
| **Gradient boosting** | A strong but simple classifier made of many small decision trees | Our "dumb robot" |

---

## Part 8. Tools and technology, explained simply

| Tool | What it is | Why we used it |
|---|---|---|
| **Python** | The programming language | Almost all AI research uses it |
| **PyTorch** | The "engine" that runs and trains neural networks | All detectors run on it |
| **open_clip, timm, Hugging Face** | Libraries and websites that provide ready-made models | To download the official CLIP model safely, with exact versions |
| **diffusers** | A library of image-generation models | Gives us the "photocopiers" (autoencoders) for experiment 12 |
| **insightface** (RetinaFace, ArcFace) | Face tools: **RetinaFace** finds faces in a frame; **ArcFace** recognises who a person is | Same face cut-out for every exam; checks that no person appears in both practice and exam |
| **OpenCV, FFmpeg** | Tools for reading, resizing and re-saving images and videos | Exact control when re-saving videos (experiment 2) and smudging them (experiment 4) |
| **scikit-learn** | A library of classic machine-learning tools | Builds the "dumb robot" and does cross-validation |
| **NumPy, pandas, SciPy** | Number-crunching and table libraries | All the statistics and tables |
| **DeepfakeBench** and the official code of Effort, Forensics Adapter and SBI | Other researchers' detectors with their trained weights | To test the published detectors fairly |
| **NVIDIA RTX 4060 (8 GB)** | Our graphics card | All training and testing. Memory-saving tricks (bf16, gradient checkpointing) made the big model fit. |
| **Paper builder scripts + Chrome** | Our scripts write the paper straight from the result files | No number is typed by hand, so no copy mistakes |
| **LaTeX (IEEE template)** | The typesetting system conferences require | The two-column submission version |
| **Git** | Saves every version of the work | Nothing is lost; every change is traceable |

---

## Part 9. What the paper claims (the core claims)

1. **Measure it.** Every exam (test set) should report how much low-level shortcut it contains, with a fair (identity-grouped) method and a confidence range.
2. **Our real-vs-real test works.** It tells whether a shortcut comes from how the dataset was saved or from the fake-maker. This is our main new method.
3. **Detectors are sensitive.** When quality differences are added on purpose, detectors change their answers, and CLIP-based and CNN-based detectors react in **opposite directions**.
4. **But shortcuts don't explain the rankings.** Removing them barely changes scores and does not change who is best. This is an honest **negative result**.
5. **Photocopy training is machine-specific.** It teaches the marks of one photocopier, not fakes in general.

**What we do NOT claim:**
- that we built the best detector (we didn't try to);
- that published scores are fake or inflated;
- that every shortcut is "cheating": we say "leakage" only where we proved it.

---

## Part 10. Why the paper is useful (benefits)

- **For people who build datasets:** a checklist and a simple test (real-vs-real) to run before releasing a dataset.
- **For people who build detectors:**
  - don't trust a single exam score too much: one exam can move by 30 points just from how it was built;
  - always report uncertainty ranges.
- **For the whole field:** a careful "no" answer to a popular worry. It stops people over-reacting by throwing away benchmarks because of shortcuts that, as far as we can measure, don't change which detector is best.
- **Fairness and honesty:** we show how to test training tricks against meaningless controls, and two popular tricks turned out weaker than they looked.
- **Repeatable:** everything is documented so others can repeat our work.

---

## Part 11. The limits of our work (things to be honest about)

- Our "dumb robot" measures one kind of shortcut. A different robot might find more.
- The real-vs-real test uses average saving settings. For DF40 it is simulated, because we didn't have the original images.
- Only 11 truly independent sources of real video, so our uncertainty ranges are wide.
- The type of fake and the amount of shortcut are mixed together, so we can't fully separate them.
- The 0.70 dividing line was chosen after seeing the data. We use it only for description.
- All detectors learned from FF++ only.
- We used 24 of the 40 DF40 methods, part of DeepSpeak, and DFDC videos from its training part.
- 6 of the 24 detectors are our own variants.

---

## Part 12. The one-minute version (for explaining to anyone)

> "Deepfake detectors are compared by their scores on test datasets. We asked whether those datasets contain shortcuts: real and fake pictures that differ in boring ways like image size or compression, so a detector could cheat. We found that most of them do. With a new 'real-vs-real' test we showed that sometimes the shortcut comes from how the dataset was saved, and sometimes from real traces of the fake-maker. Then we removed the shortcuts and re-tested 24 detectors. Scores barely moved and the ranking stayed the same. So shortcuts are real and should be reported, but they are not why the best detectors are best."

---

## Part 13. Questions your team (or a reviewer) may ask

**Q: Did we make a new deepfake detector?**
No. We trained our own CLIP detectors only so we could run controlled experiments. The paper is an **audit** of how detectors are tested.

**Q: If the shortcuts don't change the rankings, why does the paper matter?**
For three reasons. Single scores *can* move a lot. The shortcuts *can* be large. Without measuring them, nobody knew whether they changed the rankings. Now we know, and we have a method to check any new dataset.

**Q: What is our most original contribution?**
The **same-pipeline real-vs-real control** for face-deepfake test sets, combined with re-testing 24 detectors on fair (matched) exams.

**Q: Why so many statistics?**
Because the exams share sources and the differences are small. Without careful statistics we could easily fool ourselves. The first draft did, which is why we audited it.

**Q: Why AUROC and not accuracy?**
AUROC doesn't depend on choosing a yes/no threshold, and it is the standard score in this field.

**Q: What does "CLIP" mean?**
A big model from OpenAI that learned from millions of images and their captions, so it understands pictures in general. Many modern detectors start from it.

**Q: What does "separability" mean?**
How easily the real pictures can be told apart from the fake ones using only simple picture features. 0.5 means not at all; 1.0 means perfectly.

**Q: What does "construction leakage" mean?**
Separability that comes from **how the dataset was built** (sizes, file types, storage), proven with our real-vs-real test.

**Q: What is still left before submission?**
- choose a conference or journal and shorten the paper to its page limit;
- check or remove experiments 11 and 13;
- supervisor review;
- compile the LaTeX version.

---

## Part 14. Mini-dictionary

- **Deepfake:** a fake video or image of a person made by AI.
- **Detector:** a program that says whether a face is real or fake.
- **Dataset / test set:** a collection of real and fake videos used to train or test detectors.
- **Training:** teaching a detector by showing it labelled examples.
- **AUROC:** a detector's score, from 0.5 (guessing) to 1.0 (perfect).
- **Low-level features:** simple picture properties such as colour, sharpness, compression and size.
- **Separability:** how well real and fake can be told apart using only low-level features.
- **Probe ("dumb robot"):** our simple program that uses only low-level features.
- **Construction leakage:** separability caused by how the dataset was assembled.
- **Generator:** the AI method that made the fakes.
- **CLIP, CNN, ViT:** kinds of image models. CLIP and ViT are newer; CNNs are older.
- **Autoencoder ("photocopier"):** a model that squeezes and rebuilds an image, leaving its own marks.
- **Confidence interval [a, b]:** the range where the true value probably lies.
- **Bootstrap:** re-sampling the data many times to measure uncertainty.
- **Negative result:** finding that an expected effect is *not* there. It is still valuable to publish.
