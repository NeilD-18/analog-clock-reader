# Reading analog clocks

Can a small network learn to read photographs using only drawings for training?
This project compares a classifier, a sine/cosine regressor and a polar convolutional network.
Each reads a **cropped analog dial** at 128 × 128. The output is a 12-hour time, without seconds or AM/PM.
Clock detection in a larger scene is outside the experiment.

## Results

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

## Try the reader

Use Python 3.12 and run commands from the repository root. The released weights and all 40 test crops are in this repository. No GPU or model download is needed for inference.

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
```

The measured runs used Python 3.12.16, PyTorch 2.15.0, Pillow 13.0.0, NumPy 2.5.5 and Matplotlib 3.11.2. Training replaces files in `models/` and `results/`. For evaluation only, run the renderer then skip the three training commands. To score only photographs, run `python -m clockreader.evaluate --split photos` with the released weights. The full render cache uses about 470 MiB in `data/`. The two CNN runs automatically choose CUDA, MPS or CPU. Pass `--device cpu` for a CPU run. The polar training script uses the CPU. The data split and initialization use seed 2140. Exact training trajectories may differ across devices and software versions.

The first 8,000 shuffled renders are training data, the next 1,000 are validation data and the last 1,000 are the test set. Each run keeps its minimum validation loss. Test photos never enter training, tuning, or model selection. [Individual sources and licenses](photos/README.md) and the [frozen labels, crop coordinates and hashes](photos/manifest.csv) accompany the images. These public photographs replace the personal collection contemplated in the proposal. Labels were estimated visually and can be off by a minute. The separate [fine-tuning collection](adaptation/README.md) adds 90 training photos and 30 validation photos. Its [manifest](adaptation/manifest.csv) records the split, coordinates, labels, credits and hashes.

The evaluation writes per-image CSVs and JSON summaries. Hour accuracy counts the displayed hour. Minute error is the smaller distance around a 60-minute circle. Within-five includes both endpoints and ignores hour errors. Exact time requires both fields. JSON intervals use 10,000 image bootstrap draws. The paired difference is circular regression minus classification. Diagnostics measure tilt, crop shift, red second hands and a change of decoder on the same inputs. The upright control redraws the same test seeds with rotation set to zero.

## Attribution

Neil Daterao is the sole student author and presenter for COMS W 4995. OpenAI Codex assisted with implementation, data curation and visual labeling, experiment execution, analysis and preparation of the report and demo materials. Authors of the photographs retain the rights indicated in the source manifest. The project draws on the synthetic-to-real question in [Yang, Xie and Zisserman (CVPR 2022)](https://www.robots.ox.ac.uk/~vgg/research/time/). No code or data from their project are used.
