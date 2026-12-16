# Reading analog clocks

Can a small network learn to read photographs using only drawings for training?
This project compares a classifier, a sine/cosine regressor and a polar convolutional network.
Each reads a **cropped analog dial** at 128 × 128. The output is a 12-hour time, without seconds or AM/PM.
Clock detection in a larger scene is outside the experiment.

## Results after training on drawings

Each checkpoint was selected by validation loss before evaluation. MAE is in minutes. Within-five scores the minute independently of the hour.

| Test set | Reader | Correct hour | Within five | Exact minute | Minute MAE | Exact time |
|---|---|---:|---:|---:|---:|---:|
| 1,000 drawings | Classification | 92.8% | 100.0% | 63.8% | 0.54 | 62.5% |
| | Circular | 89.2% | 99.8% | 24.4% | 1.25 | 23.3% |
| | Polar | 94.6% | 100.0% | 77.9% | 0.41 | 77.9% |
| 40 photos | Classification | 10.0% | 37.5% | 7.5% | 12.40 | 5.0% |
| | Circular | 12.5% | 17.5% | 2.5% | 13.98 | 0.0% |
| | Polar | 57.5% | 67.5% | 37.5% | 6.23 | 27.5% |

The polar reader got 11 of 40 photos exactly right. Its median minute error was one minute, but eight errors of 15 minutes or more account for 188 of the 249 total minutes of error. Review [individual photo predictions](results/photos.csv), [synthetic predictions](results/synthetic.csv) or [bootstrap intervals](results/photos.json).

## Fine-tuning on photographs

After freezing the 40 test photos, I added 120 individually sourced Wikimedia Commons photos. Each reader started from its synthetic checkpoint. All layers trained on 90 photos for 12 epochs on CPU, in batches of 18, using brightness and contrast jitter, the original loss and Adam. The learning rate was 0.0001 for the two image networks and 0.0003 for the polar reader. Minimum validation loss on the other 30 photos selected epochs 6, 3 and 12, respectively. Epoch 0 in each log is the reference before any updates.

| Reader | Correct hour | Within five | Exact minute | Minute MAE | Exact time |
|---|---:|---:|---:|---:|---:|
| [Classification](results/class1_ft.csv) | 22.5% | 32.5% | 10.0% | 14.30 | 2.5% |
| [Circular](results/circle1_ft.csv) | 2.5% | 32.5% | 2.5% | 12.95 | 0.0% |
| [Polar](results/polar_ft.csv) | 72.5% | 77.5% | 42.5% | 4.08 | 40.0% |

On the same 40 test photos, the polar reader gained seven exact readings and lost two, moving from 11 to 16. Its paired 95% bootstrap interval for the change in exact time is −2.5 to +27.5 percentage points. More photos would help establish how well this improvement generalizes. The classifier lost one exact reading and the circular model still had none. See [before and after predictions](results/adapted.csv) and [paired intervals](results/adapted.json).

## Try the reader

Use Python 3.12 and run commands from the repository root. The original and fine-tuned weights and all 160 labeled crops are in this repository. No GPU or model download is needed for inference.

```sh
git clone https://github.com/NeilD-18/analog-clock-reader.git
cd analog-clock-reader
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m clockreader.predict examples/half_past.png photos/269.png
python -m clockreader.demo
```

Open [localhost:8765](http://127.0.0.1:8765). Select a sample or load your own image, center the dial and click **Read time**. Drag to move a larger image and use the slider to zoom. Press Ctrl+C in the terminal to stop. The app only listens on loopback. It processes uploads in memory.

For the command line, crop the image to a square first. Keep twelve at the top, put the hub in the center and leave a narrow margin outside the dial. The default polar model predicts 2:30 and 2:25 on the examples above. Add `--model all` to compare the three readers. Unmodified 128 × 128 crops use the same source pixels in the browser and the CLI. Dragging or zooming changes the input.

The demo and default command use the original models trained on drawings. To try a fine-tuned model, give its name explicitly. Compare the wooden clock before and after fine-tuning with these commands.

```sh
python -m clockreader.predict photos/332.png --model polar
python -m clockreader.predict photos/332.png --model polar_ft
```

The first gives 4:04 and the second gives the labeled time of 4:05. The other fine-tuned readers are `class1_ft` and `circle1_ft`.

## How it works

- [Renderer](clockreader/render.py) draws 10,000 images with Arabic or Roman numerals or ticks alone. The hour hand moves half a degree per minute. Scale, pivot, colors, hand widths, texture and rotation vary. All backgrounds are procedural or solid.
- [CNNs](clockreader/model.py) share the same four-block design. One predicts 12 hour logits and 60 minute logits. The other regresses two sine/cosine pairs. The hour decoder subtracts the predicted minute fraction before rounding.
- [Polar reader](clockreader/polar.py) estimates the pivot, samples contrast on 120 spokes, then uses circular convolutions to score both hands. It ranks all 720 legal times. The dial's top edge defines twelve, so tilt can cause a systematic error.

## Reproduce the experiment

```sh
python -m pytest -q
python -m clockreader.render
python -m clockreader.train --head circle --epochs 18
python -m clockreader.train --head class --epochs 18
python -m clockreader.polar
python -m clockreader.evaluate
python -m clockreader.diagnostics
python -m clockreader.upright
python -m clockreader.finetune
python -m clockreader.evaluate --split adapted
```

The measured runs used Python 3.12.16, PyTorch 2.15.0, Pillow 13.0.0, NumPy 2.5.5 and Matplotlib 3.11.2. Training replaces files in `models/` and `results/`. For evaluation only, run the renderer then skip the training and fine-tuning commands. To reproduce just the photo comparison, run `python -m clockreader.evaluate --split adapted` with the released weights. To score only photographs, run `python -m clockreader.evaluate --split photos` with the released weights. The full render cache uses about 470 MiB in `data/`. The two CNN runs automatically choose CUDA, MPS or CPU. Pass `--device cpu` for a CPU run. Polar training and all fine-tuning runs use the CPU. The data split and initialization use seed 2140. Exact training trajectories may differ across devices and software versions.

The first 8,000 shuffled renders are training data, the next 1,000 are validation data and the last 1,000 are the test set. Each run keeps its minimum validation loss. Test photos never enter training, tuning, or model selection. [Individual sources and licenses](photos/README.md) and the [frozen labels, crop coordinates and hashes](photos/manifest.csv) accompany the images. These public photographs replace the personal collection contemplated in the proposal. Labels were estimated visually and can be off by a minute. The separate [fine-tuning collection](adaptation/README.md) adds 90 training photos and 30 validation photos. Its [manifest](adaptation/manifest.csv) records the split, coordinates, labels, credits and hashes.

The evaluation writes per-image CSVs and JSON summaries. Hour accuracy counts the displayed hour. Minute error is the smaller distance around a 60-minute circle. Within-five includes both endpoints and ignores hour errors. Exact time requires both fields. JSON intervals use 10,000 image bootstrap draws. The paired difference is circular regression minus classification. Diagnostics measure tilt, crop shift, red second hands and a change of decoder on the same inputs. The upright control redraws the same test seeds with rotation set to zero.

## Attribution

Neil Daterao is the sole student author and presenter for COMS W 4995. OpenAI Codex assisted with implementation, data curation and visual labeling, experiment execution, analysis and preparation of the report and demo materials. Authors of the photographs retain the rights indicated in the source manifest. The project draws on the synthetic-to-real question in [Yang, Xie and Zisserman (CVPR 2022)](https://www.robots.ox.ac.uk/~vgg/research/time/). No code or data from their project are used.
