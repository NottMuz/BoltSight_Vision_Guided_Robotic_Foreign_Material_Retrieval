# Screw vision • Candidate segmentation

Open this folder (the one containing run.py) in VS Code. The first milestone produces candidate contours and filled masks for loose-object inspection. The included demo.png is a synthetic screw-like silhouette and a round distractor. Both should produce masks.

## Set up on Windows

Install Python 3.12 and the Microsoft Python extension for VS Code. In Terminal → New Terminal (PowerShell), run these commands from this folder.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py data/input/demo.png
~~~

Use Ctrl+Shift+P → Python: Select Interpreter and select the Python executable under .venv. If the folder is moved or cloned on another computer, recreate the environment. Libraries live under .venv/Lib/site-packages. Calling the interpreter directly also works when shell activation is disabled.

## Inspect and tune

Open the output folder printed by the command. Each run gets a fresh folder to keep earlier comparisons intact.

| Image | What to inspect |
|---|---|
| 01-gray | Is there a visible intensity difference between the shaft and its background? |
| 02-sharpened | Unsharp masking adds a scaled difference between the image and its Gaussian blur. Compare with --gain 0 if noise becomes prominent. |
| 03-edges | Canny's high threshold seeds strong edges. The low threshold admits connected weaker edges. Try lowering both if the outline disappears here. Raise them if pipe texture overwhelms the outline. |
| 04-closed | Dilation followed by erosion bridges small gaps. Compare --close-size 1 (no change), 3 and 5 at the same resolution. Reduce the size if the shaft merges with a seam. |
| 05-filled | All retained outer contours are filled. White pixels are candidate regions. A flood-fill check rejects outlines with too little enclosed background. --min-area is a pixel-area cutoff, so small targets may need a lower value. |
| 06-overlay | Check that each numbered contour follows one physical object's outer boundary. The number matches its candidate-N.png binary mask for that frame. |

Copy your stills into data/input. Supply individual filenames (quote paths with spaces), multiple paths, or a folder. Folder mode reads supported images directly inside it.

~~~powershell
.\.venv\Scripts\python.exe run.py "data/input/pipe 01.png" --low 30 --high 80
.\.venv\Scripts\python.exe run.py data/input --close-size 5
~~~

Start with one low-light screw image. Inspect each stage, then change one setting at a time. Check the same settings on a different screw angle and an empty pipe. Threads and reflections can form their own closed loops. A filled region is a candidate pending later classification.

## Change the input later

run.py owns file reading and output. segmentation.py accepts one uint8 BGR frame and returns a dictionary of stage images and a list of Candidate objects (each has contour coordinates and a full-resolution mask). A future RealSense colour-stream loop can call segment_frame(frame) directly. Configure BGR8 or convert RGB to BGR first. For live inspection, display the overlay and save selected frames on demand. Keep the test resolution consistent when reusing pixel-based settings.

## Start a separate GitHub project

Extract the project outside any existing repository. Open only the screw-vision folder in VS Code. After running the demo, open Source Control → Initialize Repository. Review the changes, stage the project files (including .gitignore and the synthetic demo), then commit with “Add candidate contour and mask pipeline”. Choose Publish to GitHub, select the desired account and visibility, and give the new repository its own name. If already signed in, use the existing session. Confirm the remote with git remote -v.

A commit saves a local checkpoint. Publish creates the GitHub repository and uploads the first commit. For later milestones, commit and then push from Source Control. A useful second checkpoint is a setting change verified on several real frames. Record the resolution, changed setting and observed result in the commit description. The ignore file excludes the environment, generated outputs and your own images in data/input. Commit requirements.txt so a collaborator can recreate the installation.
