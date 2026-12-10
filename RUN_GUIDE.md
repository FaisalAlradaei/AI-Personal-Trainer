# Team run guide (Dec 8–13)

What only you can do, in order. Each step says who and roughly how long.

## 1. Get the data: anyone, 10 min
1. Open https://webpages.uidaho.edu/ui-prmd/
2. Download the **Kinect** part of *Segmented Movements* and of *Incorrect Segmented Movements* (two zips, ~49 MB).

## 2. Put the code on GitHub: Student 1, 10 min
1. Create a repo `AI-Personal-Trainer` (public, or private shared with Dr Marir).
2. Unzip `AI-Personal-Trainer.zip`, then from inside the folder:
   `git init && git add . && git commit -m "Initial pipeline" && git branch -M main && git remote add origin <url> && git push -u origin main`
3. From now on, **each person commits their own changes**: the contributions section is checked against commit history.

## 3. Run the experiments on Colab: Student 2, ~1 hour (mostly waiting)
1. Open https://colab.research.google.com → Upload → `notebooks/run_all_colab.ipynb`.
2. Run cells top to bottom. Upload the repo zip (or set `REPO_URL`) and the two Kinect zips when asked.
3. **Stop at step 4** and look at the skeleton figure. Send it to Claude if unsure which panel looks like a person.
4. Step 3b (smoke test) must finish without errors before the real run.
5. At the end, `experiment_outputs.zip` downloads. **Send it to Claude** (report tables, poster, video numbers
   are built from it) and copy its folders into your local repo, then commit `results/`.

## 4. Run the app locally: Student 3, 20 min
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy models/deploy/ from experiment_outputs.zip into the repo
streamlit run app/streamlit_app.py
```
Allow camera access when the browser asks. If the webcam fails, use "Upload a video".

## 5. Record the webcam pilot clips: all three, 30 min
Follow `data/annotation_protocol.md`: per person, 5-rep clips of squat and lunge, `correct` and at least one
`incorrect-*` label, side view. Fill `data/webcam/labels.csv`, then run
`python -m src.training.evaluate_webcam` (needs the app's setup from step 4). Send the printed summary to Claude.
Do not commit the videos.

## 6. Record the demo footage: one person, 15 min
Screen-record the app (Live workout page) while one person does 3 good and 2 shallow squats side-on, then the
Model comparison page. Keep the raw recording; the 1–2 min video is edited from it (Video Demo Guideline).

## 7. Participation proof (3%): one person, 30 min
Register the team for a real, currently open event (online hackathon or workshop) that accepts this project.
Save the confirmation page/email as PDF showing event name, date and team name in `3_Participation/`.
Never edit or create a confirmation yourselves.

## 8. Writing: all three
Course rule: AI-generated text ≤ 25% of the report. Claude will supply the tables, figures, numbers and a
section-by-section fact sheet; **you write the prose** and log AI help in the AI-use statement.
