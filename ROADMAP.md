# AI Basketball Film Analysis

Build a tool that turns a stationary recording of a solo shooting workout into a shot log, reviewable clips and a breakdown of shooting percentage by spot. Start with one shooter, one basket and a fixed camera. Keep 5-on-5 game analysis for a later release.

## First experiment

Record 10 attempts from one spot with the shooter, rim and full ball flight visible. Include makes and misses. Write down the release time and result of each attempt before running the software. Keep raw footage local.

The first Python script should read an MP4 with OpenCV, report the frame rate and dimensions, run a pretrained YOLO detector and export an annotated video. Inspect the ball at release, at the top of its arc and near the rim. Document where detections disappear.

## Milestones from the original plan

These are rough effort estimates. The first demo covers only the opening steps.

- [ ] Player detection (1-2 days). Draw boxes and confidence scores over the shooter.
- [ ] Player tracking (2-4 days). Maintain a consistent ID and record foot position across frames.
- [ ] Ball tracking (3-7 days). Plot the trajectory, reject implausible jumps and flag gaps.
- [ ] Shot detection and outcomes (1-2 weeks). Mark the rim manually once per clip. Detect attempts from ball motion, prevent double counts and flag ambiguous outcomes for review.
- [ ] Shot charts and statistics (1-2 weeks). Start with manually tagged spots. For automatic court coordinates, calibrate against known court markings and use the shooter's feet at release.
- [ ] Dashboard (3-5 days). Upload footage in Streamlit, review each attempt, correct calls and filter results by workout or spot.
- [ ] Test on personal footage (1-2 weeks). Compare against hand labels on separate workouts. Collect examples of failures and publish a short demo with permission.

## Portfolio engineering plan

- Python. Separate video reading, detection, tracking, event logic and storage. Test missed frames, duplicate attempts and clips with zero shots.
- SQL. Start with SQLite. Store workouts, shots and reviews. Keep predicted and corrected outcomes separate. Query attempts, makes, misses, unresolved calls and shooting percentage by workout and spot. Exclude unresolved calls from the percentage and show how many remain.
- PyTorch. Establish a rule-based baseline first. If ball detection is the bottleneck, label frames and fine-tune a detector. If trajectories are reliable, train a small make/miss classifier on rim-relative positions and velocities. Choose one experiment based on observed errors.
- Evaluation. Split by workout before training. Match predicted attempts to hand labels one-to-one within a documented time tolerance. Report attempt precision and recall, outcome accuracy on matched classified shots, and the fraction left unresolved. Compare the baseline and model on the same held-out workouts.
- GitHub. Include setup instructions, tests, a demo, measured results, dataset size and known limitations. Only claim features and metrics already demonstrated.

## Release targets

The original estimates were 3-7 days for an annotated prototype, 3-5 weeks for a focused portfolio demo and 2-3 months for advanced work. The full checklist can take longer. For a shorter release, use manual spot labels and human review while automated tracking improves.
