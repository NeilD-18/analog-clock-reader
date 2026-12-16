# Reading analog clocks

Can a small network learn to read photographs using only drawings for training?
This project compares a classifier, a sine/cosine regressor, a polar convolutional network and two training stages of ImageNet-pretrained ResNet-18.
Each reads a **cropped analog dial** at 128 × 128. The output is a 12-hour time, without seconds or AM/PM.
Clock detection in a larger scene is outside the experiment.

**[Open the executed report notebook](report.ipynb)** to inspect predictions, compare the models and explore individual errors. The strongest reader was the fine-tuned polar model, with 16 exact times out of 40 photographs.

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

After freezing the 40 test photos, I added 120 individually sourced Wikimedia Commons photos. The three original readers started from their synthetic checkpoints. All their layers trained on 90 photos for 12 epochs on CPU, in batches of 18, using brightness and contrast jitter, the original loss and Adam. The learning rate was 0.0001 for the two image networks and 0.0003 for the polar reader. Minimum validation loss on the other 30 photos selected epochs 6, 3 and 12, respectively. Epoch 0 in each log is the reference before any updates.

| Reader | Correct hour | Within five | Exact minute | Minute MAE | Exact time |
|---|---:|---:|---:|---:|---:|
| [Classification](results/class1_ft.csv) | 22.5% | 32.5% | 10.0% | 14.30 | 2.5% |
| [Circular](results/circle1_ft.csv) | 2.5% | 32.5% | 2.5% | 12.95 | 0.0% |
| [Polar](results/polar_ft.csv) | 72.5% | 77.5% | 42.5% | 4.08 | 40.0% |

On the same 40 test photos, the polar reader gained seven exact readings and lost two, moving from 11 to 16. Its paired 95% bootstrap interval for the change in exact time is −2.5 to +27.5 percentage points. More photos would help establish how well this improvement generalizes. The classifier lost one exact reading and the circular model still had none. See [before and after predictions](results/adapted.csv) and [paired intervals](results/adapted.json).

## ResNet-18 transfer experiment

I used the [TorchVision ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) for [ResNet-18](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) and retained the full 128 × 128 crop with ImageNet normalization. I cached features from the frozen layers using unaugmented inputs. The 12 hour and 60 minute logits use the same cross-entropy losses as the small classifier.

| Test set | Trainable layers | Correct hour | Within five | Exact minute | Minute MAE | Exact time |
|---|---|---:|---:|---:|---:|---:|
| 1,000 drawings | Head | 42.5% | 64.5% | 11.6% | 6.76 | 4.6% |
| | Head + stage 4 | 83.9% | 98.2% | 29.0% | 1.38 | 26.0% |
| 40 photos | Head | 15.0% | 30.0% | 7.5% | 11.70 | 0.0% |
| | Head + stage 4 | 15.0% | 35.0% | 5.0% | 9.03 | 0.0% |
| Same 40 after photo training | Head | 17.5% | 25.0% | 7.5% | 13.60 | 0.0% |
| | Head + stage 4 | 22.5% | 52.5% | 10.0% | 8.65 | 5.0% |

[Training](clockreader/resnet.py) used Adam on the Mac GPU. First I trained the new head alone for 18 epochs at 0.001 and kept epoch 18. I restored that checkpoint and continued for 12 epochs with stage 4 at 0.0001 and the head at 0.001. Validation loss selected epoch 2 of that stage. Both variants then trained for 12 epochs on the 90 photos using the same trainable layers at one tenth of those rates. The 30 validation photos selected epochs 12 and 10. Batches contained 64 drawings or 18 photos.

On photographs, the final-stage variant got 21 minutes within five ticks after fine-tuning, but only two complete readings matched. Its advantage on drawings did not carry over to the same extent. The additional training and changes to the architecture and augmentation make it difficult to isolate the effect of pretraining. See [drawing predictions](results/resnet_synthetic.csv), [photo predictions](results/resnet_photos.csv) and [paired intervals](results/resnet_photos.json).

## Try the reader

Use Python 3.12 and run commands from the repository root. The repository includes all 160 labeled crops and the trained weights. The browser demo and original readers run offline on CPU. ResNet inference uses a one-time download of the official backbone (about 45 MB).

```sh
git clone https://github.com/NeilD-18/analog-clock-reader.git
cd analog-clock-reader
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m clockreader.predict examples/half_past.png photos/269.png
python -m clockreader.demo
```

Open [localhost:8765](http://127.0.0.1:8765). Select a sample, open **Browse all 43** for all 40 held-out photos and three drawings, or load your own image. Center the dial and click **Read time**. Drag to move a larger image and use the slider to zoom. Press Ctrl+C in the terminal to stop. The app only listens on loopback. It processes uploads in memory.

For the command line, crop the image to a square first. Keep twelve at the top, put the hub in the center and leave a narrow margin outside the dial. The default polar model predicts 2:30 and 2:25 on the examples above. Add `--model all` to compare the three readers. Unmodified 128 × 128 crops use the same source pixels in the browser and the CLI. Dragging or zooming changes the input.

The browser shows a single prediction from the **fine-tuned polar model** (`polar_ft`). Open **Compare models** underneath to see the original and fine-tuned predictions side by side for the same crop. The demo includes polar, classification and circular regression, plus both ResNet-18 variants if the ImageNet backbone is already cached. To include ResNet on a fresh install, run the ResNet command below once and restart the demo.

The CLI defaults to the original polar model. Use `--model polar_ft` to match the main browser result. Compare the wooden clock before and after fine-tuning with these commands.

```sh
python -m clockreader.predict photos/332.png --model polar
python -m clockreader.predict photos/332.png --model polar_ft
```

The first gives 4:04 and the second gives the labeled time of 4:05. The other fine-tuned readers are `class1_ft` and `circle1_ft`.

The ResNet checkpoints store the trained layers. TorchVision fetches the remaining pretrained layers on first use and reuses its cache. Choose `resnet_frozen`, `resnet_last`, `resnet_frozen_ft` or `resnet_last_ft`.

```sh
python -m clockreader.predict photos/269.png --model resnet_last_ft
```

## Run the report notebook

From the repository root in the same virtual environment, run the following commands.

```sh
python -m pip install -r requirements-notebook.txt
python -m jupyter lab report.ipynb
```

Choose **Run All Cells**. No training or render cache is needed. The notebook checks photo hashes and split sizes, recomputes the five metrics from individual predictions, estimates paired intervals, and runs inference. It also shows a gallery of overlapping hands, Roman numerals and an off-by-one hour error. If the ImageNet weights are absent, the notebook uses saved ResNet predictions. Set `DOWNLOAD_IMAGENET = True` in the first cell to download the backbone and run all ten checkpoints on the 40 photos.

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
python -m clockreader.resnet
python -m clockreader.evaluate --split resnet
```

The measured runs used Python 3.12.16, PyTorch 2.15.0, TorchVision 0.29.2, Pillow 13.0.0, NumPy 2.5.5 and Matplotlib 3.11.2. Training replaces files in `models/` and `results/`. For evaluation only, run the renderer then skip the training and fine-tuning commands. To reproduce just the photo comparison, run `python -m clockreader.evaluate --split adapted` with the released weights. To score only photographs, run `python -m clockreader.evaluate --split photos` with the released weights. The full render cache uses about 470 MiB in `data/`. The two CNN runs automatically choose CUDA, MPS or CPU. Pass `--device cpu` for a CPU run. The original photo fine-tuning runs and polar training use the CPU. ResNet supports the same device options as the two CNNs. The data split and initialization use seed 2140. Exact training trajectories may differ across devices and software versions.

The first 8,000 shuffled renders are training data, the next 1,000 are validation data and the last 1,000 are the test set. Each run keeps its minimum validation loss. Test photos never enter training, tuning, or model selection. [Individual sources and licenses](photos/README.md) and the [frozen labels, crop coordinates and hashes](photos/manifest.csv) accompany the images. These public photographs replace the personal collection contemplated in the proposal. Labels were estimated visually and can be off by a minute. The separate [fine-tuning collection](adaptation/README.md) adds 90 training photos and 30 validation photos. Its [manifest](adaptation/manifest.csv) records the split, coordinates, labels, credits and hashes.

The evaluation writes per-image CSVs and JSON summaries. Hour accuracy counts the displayed hour. Minute error is the smaller distance around a 60-minute circle. Within-five includes both endpoints and ignores hour errors. Exact time requires both fields. JSON intervals use 10,000 image bootstrap draws. Paired differences compare circular regression with classification, photo-tuned models with their starting checkpoints, and the last-stage ResNet with the frozen variant. Diagnostics measure tilt, crop shift, red second hands and a change of decoder on the same inputs. The upright control redraws the same test seeds with rotation set to zero.

## Attribution

Neil Daterao is the sole student author and presenter for COMS W 4995. OpenAI Codex assisted with implementation, data curation and visual labeling, experiment execution, analysis and preparation of the report and demo materials. Authors of the photographs retain the rights indicated in the source manifest. The project draws on the synthetic-to-real question in [Yang, Xie and Zisserman (CVPR 2022)](https://www.robots.ox.ac.uk/~vgg/research/time/). No code or data from their project are used.
