# Video demo: script and shot list (1 min 50 s)

Course rules: 1–2 min · MP4 16:9 1080p · one narrator · captions bottom centre · at least one REAL clip of the
working system · every number = report/GitHub · no real faces (blur yours) · no real brands · ends with logo,
tagline, GitHub QR, "Made with Claude + Gemini" · upload to YouTube (unlisted) and test in a private window.

Style words for EVERY Gemini prompt (keeps shots consistent):
`clean modern minimal 3D illustration, deep navy background, teal and purple accent light, soft studio lighting,
faceless stylised figure, no text, no logos, 16:9`

## Narration (≈ 215 words, calm pace)

1. **Hook (0–10 s)** — Every evening, millions of people train alone at home, with no coach watching.
2. **Problem (10–20 s)** — Apps can count repetitions. They rarely tell you whether a squat was done right.
3. **Introduce (20–30 s)** — Introducing AI Personal Trainer: a webcam coach that runs entirely on your laptop.
4. **Architecture (30–50 s)** — MediaPipe finds thirty-three body landmarks. A rep counter cuts each squat or lunge,
   turns it into sixty frames of twenty-four joint-angle features, and a tiny LSTM, compressed to eight-bit integers,
   judges the form.
5. **Scenario (50–75 s)** — Here it is live. The skeleton tracks the body, every rep is counted, the exercise is
   recognised, and angle-based cues suggest what to adjust.
6. **Results (75–100 s)** — We trained on the UI-PRMD movement dataset, ten people, four hundred reps, tested on
   people the model never saw. Surprise: a six-thousand-parameter frame model scored 73.9 F1, beating the LSTM at
   68.6. Shuffling frame order even helped, plus four points. Eight-bit quantisation shrank the LSTM by seventy-one
   percent with no accuracy loss, but it ran nine times slower on our CPU. And the form verdict does not yet transfer
   from depth camera to webcam.
7. **Close (100–115 s)** — AI Personal Trainer. Tiny models, honest numbers. Code on GitHub.

## Shot list (12 shots)

| # | Time | Image prompt (Gemini) + style words | Motion prompt | On-screen label |
|---|---|---|---|---|
| 1 | 0–5 | Living room at dusk, faceless figure starting a squat on a yoga mat | slow dolly-in | "Training alone" |
| 2 | 5–10 | City windows at night, many small lit rooms with figures exercising | slow pan right | "Millions train at home" |
| 3 | 10–15 | Phone on the floor showing a rep counter, figure squatting with rounded back | gentle zoom on phone | "Counting ≠ coaching" |
| 4 | 15–20 | Close-up of knees caving inward during a squat, red glow on knees | slow push-in | "Is this rep correct?" |
| 5 | 20–30 | Laptop on a desk with a glowing teal skeleton hovering above it | orbit 20° | "AI Personal Trainer" |
| 6 | 30–40 | **REAL:** `report/figures/fig1_architecture.png`, reveal boxes left to right | wipe reveal | "MediaPipe → rep counter → 60 × 24 features" |
| 7 | 40–50 | Abstract LSTM cells as glowing rings compressing into small cubes | rings shrink to cubes | "LSTM, INT8: 0.07 MB" |
| 8 | 50–62 | **REAL:** your screen recording, squats (face blurred) | as recorded | "Live: skeleton · rep count" |
| 9 | 62–75 | **REAL:** your screen recording, lunges + cue panel | as recorded | "Exercise recognised · rule cues" |
| 10 | 75–88 | **REAL:** bar chart from `report/figures/fig3_quality_vs_latency.png` or poster strip | slow zoom | "M0 73.9 · M1 68.6 · M2 68.6 macro-F1" |
| 11 | 88–100 | **REAL:** `report/figures/fig4_ablation.png` | highlight bars | "Shuffled frames +4.0 · INT8 −71% size, 9× slower" |
| 12 | 100–115 | Navy end card: project name, tagline, GitHub QR (`report/figures/qr_github.png`) | fade in | "Tiny models, honest numbers · Made with Claude + Gemini" |

Caption checks: all numbers above appear in Table 2/3 of the report and in `results/`.
"Real" clips: shots 6, 8–11. AI scenes: 1–5, 7, 12. No simulated results are shown.

## Editing (CapCut)
1. Import clips in order; set each AI shot to its time slot (5–8 s clips trimmed to fit).
2. Record the narration (your voice or an AI voice) in one take per part; place under the shots.
3. Captions: Text → Auto captions → bottom centre; check spelling of numbers.
4. Blur your face in shots 8–9: Effects → Body → Mosaic / Blur, track the head.
5. Soft background music at −20 dB. Export MP4, 1080p, 30 fps. Length must be ≤ 2:00.
6. Upload to YouTube as **Unlisted**; open the link in a private window to test; put it on the report title page.
