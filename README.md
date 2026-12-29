# ShopSense · Retail ML dashboard

Compare daily sales forecasts with actual revenue, analyze a CSV of reviews, and identify products or shortlist cars from a photo. Run the dashboard with [Docker Compose](#getting-started) or [Kubernetes on kind](#optional-kubernetes-deployment).

**[Watch the 2-minute dashboard tour](docs/dashboard/walkthrough.mp4)** · [What the demo covers](#demo) · [Run ShopSense locally](#getting-started)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5?logo=kubernetes&logoColor=white)

## Table of contents

1. [Overview](#overview)
2. [Demo](#demo)
3. [Architecture](#architecture)
4. [Models and results](#models-and-results)
5. [Tech stack](#tech-stack)
6. [Repository structure](#repository-structure)
7. [API reference](#api-reference)
8. [Getting started](#getting-started)
9. [Resource limits](#resource-limits)
10. [Share a public link](#share-a-public-link-optional)
11. [Troubleshooting](#troubleshooting)
12. [Limitations](#limitations)
13. [Design decisions and lessons learned](#design-decisions-and-lessons-learned)
14. [Future work](#future-work)
15. [Author and license](#author-and-license)

## Overview

ShopSense uses four CPU-based services to answer common retail questions.

| Job | What it does | Model |
|---|---|---|
| Photo recognition | Identifies the object in a photo | ResNet18 (CNN) + CLIP (transformer) |
| Sales forecasting | Predicts the next days of sales from the last 30 days | RNN and LSTM |
| Review sentiment | Tells whether a review is positive or negative | DistilBERT (transformer) |
| Car Finder (India) | Matches a car photo to a catalog of cars sold in India and shows engine specs and prices | CLIP (transformer) + a JSON catalog |

The project was built to cover the full path of a deep learning system: training models in PyTorch, serving each one as its own API, packaging them in Docker images, and running them on Kubernetes with health checks, resource limits and a single entry point.

Every model type in the brief is used, each for a task it suits:

- **CNN:** ResNet18 for image recognition (and a Fashion-MNIST CNN trained from scratch, kept in the repo).
- **Transformers:** DistilBERT for sentiment and CLIP for open-vocabulary image matching.
- **RNN and LSTM:** two recurrent models trained on the same forecasting task and compared.

## Demo

[![Watch the ShopSense dashboard tour](docs/dashboard/forecast.png)](docs/dashboard/walkthrough.mp4)

**[Watch the captioned walkthrough (MP4)](docs/dashboard/walkthrough.mp4)** · [Mobile layout](docs/dashboard/mobile.png) · [CSV results](docs/dashboard/reviews.png)

This silent recording shows all four features running locally with Docker Compose. If GitHub shows a file page, choose **Download raw file** to play the MP4 locally.

| Time | Chapter | What to try |
|---|---|---|
| 0:00 | Sales forecast | Change the forecast to 14 days, compare LSTM and RNN predictions against actual sales, then download the daily results. |
| 0:31 | Review sentiment | Upload the [five sample reviews](ui/reviews.csv) and filter the predictions. Check review #4 to see why a confident prediction can still be wrong. |
| 1:00 | Photo recognition | Add “Tata Nexon” as a candidate label and compare CLIP’s ranking with ResNet18’s suggestions. |
| 1:22 | Car Finder | Use the same photo, select Tata and compare the top three matches. Expand a match to see the sources behind its specifications. |

Why do the two photo results differ? Recognition compares a short list that includes the label you typed. Car Finder compares catalog entries, then filters by make. In this recording it ranks the Harrier first and the Nexon second. Treat the results as a shortlist.

The video uses a [Tata Nexon photo](https://commons.wikimedia.org/wiki/File:Tata_Nexon_Blue_Dual_Tone.jpg) released into the public domain by Keithkberger.

## Architecture

Compose serves the dashboard from NGINX and routes API requests over an internal network. Only the dashboard port is published to the host. Kubernetes uses the same images, with ingress routing as shown below.


```mermaid
flowchart LR
    B[Browser] --> I[NGINX Ingress<br/>localhost:8080]
    I -->|/| UI[ui<br/>static demo page]
    I -->|/resnet| R[resnet<br/>ResNet18 CNN]
    I -->|/clip| C[clip<br/>CLIP ViT-B/32<br/>+ car catalog]
    I -->|/forecast| F[forecast<br/>RNN + LSTM]
    I -->|/sentiment| S[sentiment<br/>DistilBERT]
```

- Each model is its own **microservice**: one FastAPI app, one Docker image, one Kubernetes Deployment and Service. A crash or memory problem in one service does not take the others down, and Kubernetes restarts failed pods.
- All services share one **base image** (Python 3.12 slim + CPU-only PyTorch + FastAPI), so the large PyTorch layer is downloaded and stored only once.
- A single **NGINX Ingress** exposes everything on one address and routes by path (`/resnet`, `/clip`, `/forecast`, `/sentiment`, and `/` for the page). The ingress strips the path prefix, so each service still serves its endpoints from `/`.
- The cluster is created with **kind** (Kubernetes in Docker), which runs on a normal laptop with no cloud account.
- Each Deployment has **readiness probes** on `/health` and **CPU and memory requests and limits**.

### How the photo recognition pipeline works

1. The page shrinks the photo (max 512 px) and sends it to `/resnet/predict`.
2. ResNet18 (a CNN pretrained on ImageNet, 1,000 classes) returns its top 5 guesses.
3. The page sends the same photo to `/clip/classify` with those 5 labels plus any extra labels typed by the user.
4. CLIP (a transformer that matches images with text) scores each label against the photo and returns the best matches.

The CNN proposes and the transformer verifies. CLIP can only choose among the labels it receives, so if the right answer is in neither the CNN's guesses nor the extra labels, add it as an extra label.

## Models and results

### 1. Fashion-MNIST CNN (trained from scratch)

| | |
|---|---|
| Dataset | Fashion-MNIST, 60,000 train and 10,000 test images, 28x28 grayscale, 10 classes |
| Architecture | 2 convolution blocks (32 and 64 filters, ReLU, max-pool), then a 128-unit dense layer with dropout 0.3 |
| Training | Adam, learning rate 1e-3, batch size 64, 4 epochs, CPU |
| **Test accuracy** | **91.24%** |

This model is kept in the repository (`cnn/`) as the "CNN trained from scratch" example. It is not used in the live demo, because it only knows 10 fashion classes and does poorly on real-world photos (see [Limitations](#limitations)). Its Kubernetes manifest is stored in `k8s/archive/`.

### 2. Sales forecasting: RNN vs LSTM

| | |
|---|---|
| Data | [UCI Online Retail](https://doi.org/10.24432/C5BW33), 373 calendar days of gross sales in GBP from one UK retailer |
| Setup | 30-day input window, predict the next day, hidden size 64, Adam (learning rate 5e-3), 30 epochs |
| Split | 298 training days through 24 September 2011 and 75 test days through 8 December 2011. Only training data determines normalization. |

Each cell shows **MAE / RMSE** in pounds, rounded to the nearest pound. Lower is better. Each column measures the error on that specific future day.

| Method | Day 1 | Day 3 | Day 7 | Day 14 |
|---|---:|---:|---:|---:|
| Repeat the last value | 23,524 / 30,217 | 30,500 / 37,090 | 12,314 / 17,421 | 12,682 / 18,337 |
| Repeat the last week | 13,067 / 19,030 | 12,938 / 19,059 | 12,314 / 17,421 | 12,682 / 18,337 |
| RNN | 17,264 / 22,518 | 17,851 / 24,025 | 18,511 / 25,037 | 21,259 / 28,065 |
| LSTM | 14,416 / 18,727 | 14,256 / 19,262 | 12,167 / 17,012 | 13,821 / 19,254 |
| Test windows | 75 | 73 | 69 | 62 |

Repeating the previous week had the lowest MAE on days 1 and 3 and tied with the last value on day 14. The LSTM won on day 7 by £147 MAE (1.2%) and had the lowest RMSE on days 1 and 7. This single test period includes the run-up to Christmas, so the ranking may vary across seasons.

Each model starts with 30 observations and feeds its own predictions back into the window, flooring gross sales at zero. Only windows with an observed target are scored. The dashboard example uses 26 August through 24 September 2011 as input. The table and CSV include subsequent actuals for comparison. Custom histories show only predictions and the weekly baseline.

**Data preparation.** [Daily totals](forecast/retail.csv) are adapted from Daqing Chen, *Online Retail* (2015), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We sum positive quantities times positive unit prices across all destinations, omit cancelled invoices and exclude the partial final day (9 December 2011). The 69 days without qualifying sales are recorded as zero. No customer identifiers are included.

Run `python forecast/train.py` from the repository root to regenerate weights, [metrics](forecast/metrics.json) and the comparison chart. Rebuild the forecast and UI images together. Old synthetic weights are incompatible with the new normalization. To rebuild the daily CSV from UCI, install `openpyxl` and run `python forecast/prepare_retail.py`. The script caches the original workbook archive under ignored `data/`.

For custom training, pass `--csv data/sales.csv` explicitly. Supply consecutive daily rows in ascending order with columns `date,sales` and nonnegative GBP totals. This overwrites local model artifacts and metrics. The dashboard example remains the UCI series.

![Forecast comparison](forecast/comparison.png)

### 3. Review sentiment: DistilBERT

| | |
|---|---|
| Starting checkpoint | [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) |
| Dataset | Amazon phone and accessory review sentences from UCI Sentiment Labelled Sentences |
| Split | 787 training examples and 200 held-out examples (100 per class), seed 42 |
| Training | Last transformer block and classification head, AdamW, learning rate 2e-5, batch size 16, 128 tokens, one epoch on CPU |
| Test accuracy | 91% before and after fine-tuning (182 of 200). The adapted model got 91 of 100 examples correct in each class. |

The training script removes duplicates after folding case and normalizing whitespace, then splits each class separately. It writes [before and after metrics](sentiment/metrics.json) for the same 200 sentences. Confusion matrix rows are actual labels and columns are predicted labels, both in negative, positive order.

The [sample CSV result](docs/dashboard/reviews.png) includes a confident mistake. The model classified “Terrible reception, I returned it.” as positive with a score of 93.8%. Review individual predictions before using the totals for decisions.

For an existing installation, rerun `python sentiment/train.py` and rebuild the sentiment and UI images. The script downloads the UCI archive to `data/amazon-sentences.zip` and writes local weights under `sentiment/model/`.

### 4. ResNet18 (pretrained CNN)

ResNet18 with torchvision's ImageNet weights (`IMAGENET1K_V1`), used as-is for 1,000-class image recognition. The image is preprocessed with the weights' own transform (resize, center crop to 224, normalize). The service returns the top 5 classes with confidences.

### 5. CLIP (pretrained transformer)

`openai/clip-vit-base-patch32`, used for zero-shot image classification: each candidate label is turned into the prompt "a photo of a {label}", and the image is scored against all prompts. Up to 50 labels per request.

### 6. Car Finder (CLIP + catalog)

The Car Finder answers "which car is this, and what are its specs?" for cars sold in India. It is two separate problems:

1. **Recognition:** CLIP scores the photo against a text label for every car in the catalog (for example "Maruti Suzuki Swift hatchback") and against a few non-car prompts (truck, person, building and so on). If a non-car prompt wins, the service says the photo does not look like a catalog car. Otherwise it returns the top 3 cars, with a "not sure" flag when the match is weak or too close.
2. **Specs:** no image model knows horsepower or price. They come from `clip/catalog.json`, a file of cars, each with generation, years, engine variants (cc, power, torque, gearbox), an ex-showroom price range, the source and the date it was checked.

| Catalog status | Count |
|---|---|
| Cars with specs, prices and sources | 16 |
| Engine displacement only | 4 |
| Name and body only | 143 |
| Fully verified entries | 0 |

The dashboard compares up to three candidates and shows available variants and sources under each model. Engine displacement was checked against Maruti Suzuki's India pages for Swift, Alto K10, S-Presso, Wagon R, Celerio, Dzire, Eeco and Ertiga. Each `manufacturer_engine` field links to the corresponding source. These checks cover displacement only. Confirm prices and exact variants independently.

To add a car, copy an existing entry in `clip/catalog.json`, fill in the fields from the manufacturer's page, and run:

```bash
python clip/validate_catalog.py clip/catalog.json
```

The validator checks that every entry has the required fields and flags missing or zero values. Cars added by name only use `"status": "name_only"` and need only a few fields.

#### Car Finder evaluation

| Input | Correct first match | Correct within top 3 | Uncertain |
|---|---:|---:|---:|
| Photo alone | 16/44 (36.4%) | 25/44 (56.8%) | 8 |
| Photo with correct make supplied | 22/44 (50.0%) | 34/44 (77.3%) | 20 |

This preliminary check uses [44 Wikimedia Commons exterior photos](clip/car_photos.csv) covering 25 catalog model families. Labels come from filenames and vehicle articles. Images can show different markets, trims and generations. The sample is uneven, with multiple views of some cars. It includes no negative examples. Neither mode rejected any of these photos. These numbers do not measure exact generation recognition or general accuracy on Indian street photos.

The optional make restricts the shortlist after scoring. Scores remain relative to the full catalog. A wrong hint can exclude the correct model. The service warns about weak matches, near ties and conflicting makes. These rules are heuristic and can miss confident errors. Always check the shortlist.

To repeat the evaluation, place the referenced photos in `data/cars/` under the manifest filenames, subject to the source terms. Only links and labels are included. After downloading CLIP weights, run `python -m clip.evaluate_cars clip/car_photos.csv data/cars` from the repository root. To use your own photos, supply a CSV with `filename,car_id` columns and a local photo directory.

#### Car Finder inference speed

At startup, the service encodes the 163 car prompts and 12 non-car prompts once. Each request encodes only the image and compares it with the cached vectors (350 KiB). Restart the service after changing the catalog. Custom labels in `/classify` still run through the text encoder on each request.

After downloading the model, run `OMP_NUM_THREADS=1 python -m clip.benchmark` from the repository root. The benchmark warms up both paths on five screenshots from `docs/`, then alternates their order over 20 single-image runs per path.

| CLIP ViT-B/32 on CPU | Median model time per image |
|---|---:|
| Original, with pre-tokenized prompts | 8,322.5 ms |
| Cached text embeddings | 346.4 ms |

This run measured a **24.0× speedup** on one AMD EPYC 7763 CPU thread with PyTorch 2.16.0+cpu and Transformers 5.27.1. Timings exclude startup, image preprocessing and HTTP handling. All 175 logits and the top three car rankings matched on every screenshot. This checks numerical agreement only. Recognition accuracy requires labeled photos.

## Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch (CPU build), torchvision, Hugging Face Transformers and Datasets |
| Services | FastAPI, Uvicorn, Pydantic |
| Packaging | Docker (shared base image, one image per service) |
| Orchestration | Kubernetes (kind), NGINX Ingress Controller |
| Frontend | HTML, CSS and vanilla JavaScript with an interactive SVG chart served by NGINX |
| Workflow | Git with one branch per feature and Conventional Commits |

## Repository structure

```
shopsense-dl/
├── base/          Shared Docker base image (Python + CPU PyTorch + FastAPI)
├── cnn/           Fashion-MNIST CNN: training code and original service (not in the live demo)
├── resnet/        Pretrained ResNet18 service (CNN used in the demo)
├── clip/          CLIP service: zero-shot labels and the Indian Car Finder (catalog.json, validate_catalog.py)
├── forecast/      RNN and LSTM: data, training, evaluation, service
├── sentiment/     DistilBERT fine-tuning and service
├── ui/            Demo page and its Dockerfile
├── compose.yaml    Local services and health checks
├── compose.nginx.conf   API routes for Compose
├── scripts/       Live smoke checks
├── tests/         Offline tests
├── k8s/           Kubernetes manifests
│   ├── kind/      kind cluster config (maps host port 8080 to the ingress)
│   └── archive/   Manifests for services not used in the live demo
├── requirements.txt
└── README.md
```

Large files are not stored in git: trained weights (`*.pt`), the Hugging Face model folders and the downloaded datasets are created locally by the training and download scripts.

## API reference

Both deployments route requests through NGINX at `http://127.0.0.1:8080`. Every service also has `GET /health`.

| Service | Method and path | Input | Output |
|---|---|---|---|
| resnet | `POST /resnet/predict` | image file (`file`) | top 5 ImageNet labels with confidences |
| clip | `POST /clip/classify` | image file (`file`), optional `labels` (comma separated, 2 to 50) | top matches among the labels |
| clip | `GET /clip/makes` | none | supported make names |
| clip | `POST /clip/cars` | image file (`file`), optional `make` from the list | top 3 catalog cars with specs and prices, an `uncertain` flag and `reasons`, or a message if the photo is not a catalog car |
| forecast | `POST /forecast/forecast` | JSON: `history` (30 numbers), `model` (`rnn` or `lstm`), `days` (1 to 14) | list of forecast values |
| sentiment | `POST /sentiment/sentiment` | JSON: `text` | `positive` or `negative` with confidence |
| sentiment | `POST /sentiment/batch` | multipart `file` with a UTF-8 CSV | positive and negative counts plus reviews in input order |

Image endpoints accept files up to 5 MiB and 16 megapixels. The page downsizes photos before upload. Run local services from the repository root (for example, `python -m uvicorn clip.app:app`) so Python can find the shared image reader. Rebuild the base image when that reader changes.

Upload up to 100 reviews (512 KiB) with one column named `review`. Other columns are ignored. Quote commas and embedded newlines. A malformed row rejects the file before inference. Remove personal data before uploading. The server processes eight reviews at a time and returns text, label, confidence and truncation flag per review.

Reviews must contain 1–5,000 characters after trimming. The sentiment response includes `truncated: true` if the review exceeded the 128-token model input.

Examples:

```bash
# ResNet18 top 5 guesses
curl -F "file=@photo.jpg" localhost:8080/resnet/predict

# CLIP with your own labels
curl -F "file=@photo.jpg" -F "labels=sandal, sneaker, handbag, boot" localhost:8080/clip/classify

# 3-day forecast (history must contain exactly 30 values)
curl -X POST localhost:8080/forecast/forecast \
  -H "Content-Type: application/json" \
  -d @forecast/sample.json

# Batch sentiment
curl -F "file=@ui/reviews.csv" localhost:8080/sentiment/batch

# Sentiment
curl -X POST localhost:8080/sentiment/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "Great product, totally worth the price!"}'
```

Each service also serves interactive API docs at `/docs` when run on its own.

Forecast inputs and outputs are daily gross amounts in GBP. Compare longer forecasts against the weekly baseline.

## Getting started

### Prerequisites

- Linux, macOS or WSL2 with Python 3.12
- Docker with BuildKit and Compose v2.20 or later. Only the optional cluster needs [kind](https://kind.sigs.k8s.io/) and `kubectl`.
- About 15 GB of free disk space and 8 GB of RAM (CPU only, no GPU needed)

### 1. Clone and set up the environment

```bash
git clone https://github.com/Ritik0835/shopsense-dl.git
cd shopsense-dl
python3.12 -m venv .venv
source .venv/bin/activate          # In Fish use source .venv/bin/activate.fish
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run `python -m unittest discover -s tests -v` from the repository root to check input handling without downloading trained weights.

### 2. Train and download the models

Run these from the repository root with internet access. The archived Fashion-MNIST example is optional. Weights are written next to each service and are not committed to git.

```bash
python forecast/train.py     # RNN and LSTM on the included UK retail data
python sentiment/train.py    # DistilBERT fine-tune (slowest step on CPU)
python resnet/download.py    # pretrained ResNet18 weights (about 45 MB)
python clip/download.py      # pretrained CLIP (about 600 MB)
python clip/validate_catalog.py clip/catalog.json   # check the car catalog file
```

### 3. Run with Docker Compose

Build the shared CPU image first. From the repository root, run

```bash
docker build -t shopsense-base ./base
docker compose up --build --wait --wait-timeout 300
docker compose ps
python scripts/smoke.py
```

Open [the local dashboard](http://127.0.0.1:8080/) on the computer running ShopSense. The status menu should show four online APIs. The smoke test checks the dashboard assets, both forecasting models, single and batch sentiment, photo recognition, Car Finder and invalid image handling.

Use `docker compose logs --tail 60` to diagnose startup. If the port is occupied, set `export PORT=8081` in your shell and run `python scripts/smoke.py http://127.0.0.1:8081` against the new port. Rebuild the affected images after changing weights, metadata or the car catalog. Stop the stack with `docker compose down`.

### Optional Kubernetes deployment

Use a disposable local kind cluster. Stop Compose first to free port 8080. The following Bash commands use the images built in step 3. If you skipped Compose startup, run `docker build -t shopsense-base ./base` followed by `docker compose build` first.

```bash
kind create cluster --name shopsense --config k8s/kind/cluster.yaml
kind load docker-image --name shopsense shopsense-{forecast,clip,sentiment,resnet,ui}:latest
bash scripts/deploy-kind.sh
python scripts/smoke.py
```

The cluster binds to loopback. The ingress controller is for local demonstration only. To remove this demo cluster, run `kind delete cluster --name shopsense`.

### Automated checks

[ShopSense checks](.github/workflows/checks.yml) runs on pushes and pull requests. It checks Python, dashboard JavaScript, Compose configuration, catalog integrity and the UI image. Its unit tests use local data and model substitutes, so they run without trained weights.

[ShopSense integration](.github/workflows/integration.yml) runs on deployment configuration and smoke test changes, or manually via GitHub Actions once merged. It prepares models, builds containers, checks predictions in Compose and repeats those checks on kind. The live checks confirm service behavior. The model evaluation sections above report accuracy separately.

## Resource limits

In Kubernetes, requests and limits are set per Deployment so the whole system fits on a laptop with 8 GB of RAM.

| Service | Memory request / limit | CPU request / limit |
|---|---|---|
| forecast | 256 Mi / 512 Mi | 100m / 500m |
| resnet | 256 Mi / 768 Mi | 100m / 500m |
| sentiment | 768 Mi / 1.5 Gi | 200m / 1000m |
| clip | 1 Gi / 2 Gi | 200m / 1000m |
| ui | 32 Mi / 64 Mi | 25m / 100m |

## Share a public link (optional)

The demo has no authentication or rate limiting. Keep it on localhost when using customer data. For a temporary public demo with sample inputs only, a Cloudflare quick tunnel can forward the local port.

```bash
cloudflared tunnel --url http://localhost:8080
```

It prints a temporary `trycloudflare.com` address. The link works only while your computer, the local stack and the tunnel are running, and the address changes each time. The services have no authentication, so share the link only for a demo and stop the tunnel afterwards.

## Troubleshooting

| Problem | Fix |
|---|---|
| Old dashboard after a Git pull | Check `docker ps` for the owner of port 8080. If it is `shopsense-control-plane`, update the kind deployment below. For Compose, run `docker compose up -d --build ui`. |
| `COPY --chmod` requires BuildKit | Install Docker Buildx and check `docker buildx version` before rebuilding the UI. |
| Smoke test cannot import `httpx` | Activate the project environment and run `python -m pip install -r requirements.txt`. |
| CLIP or ResNet cannot import `base.image_input` | Rebuild `shopsense-base` from `./base`. Verify it with `docker run --rm shopsense-base python -c "from base.image_input import read_image"` before rebuilding the service. |
| `localhost:8080` gives `Connection reset` or `404` | The ingress controller is not running, or no Ingress exists. Check `kubectl get pods -n ingress-nginx` and `kubectl get ingress` |
| Ingress controller image cannot be pulled | Check registry connectivity and inspect the pinned image in the controller manifest. |
| Pod in `ErrImagePull` for a project image | Load it into the cluster with `kind load docker-image ... --name shopsense` and make sure `imagePullPolicy: IfNotPresent` is set |
| Pod `OOMKilled` | Close other heavy applications, or raise that Deployment's memory limit |
| `address already in use` on port 8080 | For Compose, run `PORT=8081 docker compose up -d` and open `http://127.0.0.1:8081/` |
| Docker build fails with `pull access denied for shopsense-base` | Build the base image first: `docker build -t shopsense-base ./base` |

### Update a running kind deployment

Docker and kind keep separate image stores. For example, to refresh the UI from a clean checkout, use a new image tag and verify it inside the cluster before changing the Deployment. Run this in Bash from the repository root.

```bash
tag=$(git rev-parse --short HEAD)
docker build -t "shopsense-ui:$tag" ./ui &&
  kind load docker-image "shopsense-ui:$tag" --name shopsense &&
  docker exec shopsense-control-plane crictl inspecti "shopsense-ui:$tag" >/dev/null &&
  kubectl --context kind-shopsense set image deployment/ui "ui=shopsense-ui:$tag" &&
  kubectl --context kind-shopsense rollout status deployment/ui --timeout=180s
```

If the image is missing, check the import output and run `docker exec shopsense-control-plane crictl images`. For a pod in `CrashLoopBackOff`, run `kubectl --context kind-shopsense get pods` and inspect the failing pod with `kubectl --context kind-shopsense logs POD_NAME --previous`.

## Limitations

- **Forecasting** covers one retailer and only about a year of observations. Zero-sales dates may reflect closures or missing records. Models do not see holidays or promotions.
- **Sentiment** uses short English product review sentences. The test set covers phones and accessories. Neutral and mixed reviews still receive a binary prediction. Confidence scores have not been calibrated.
- **The Fashion-MNIST CNN only knows 10 classes** and cannot answer "none of these", so it forces every image into one of them. It was trained on tiny, clean, grayscale dataset images and performs poorly on real photos. This is why the demo uses pretrained models for recognition.
- **ResNet18 has a fixed 1,000-class vocabulary** and no exact label for many everyday items (for example "plastic chair"). Its top-5 list is a guide, not a guarantee.
- **CLIP only chooses among the labels it is given**, and similar categories (for example sandal and flip-flop) can be confused. Treat low confidence as a guess.
- **Car data is incomplete.** Only 16 cars have detailed variants and prices. Manufacturer links confirm selected engine sizes only. Prices may be outdated.
- **Car matching is approximate.** CLIP was not trained to tell apart similar car models or generations, so look-alike cars and facelifts get confused. The names of the name-only cars come from my own knowledge, so some may no longer be on sale and recent launches may be missing.
- **Single-node, local cluster.** There is no authentication, TLS, autoscaling or persistent storage, and the public link depends on a temporary tunnel.

## Design decisions and lessons learned

- **One service per model** instead of one big app: independent images and limits, and a failing model cannot take down the others.
- **A shared base image** keeps the heavy PyTorch layer stored once and speeds up rebuilds.
- **Chronological split and train-only normalization** for the forecasting data, to avoid leaking information from the test period. Two simple baselines are reported so the models' numbers have context.
- **Custom model vs pretrained model, compared honestly.** The from-scratch CNN scores 91% on its own dataset yet fails on real photos; pretrained models handle real photos. Seeing that gap was the main lesson of the image part.
- **Hybrid CNN + transformer pipeline** instead of a single model: the CNN narrows the options and the transformer re-scores them with text labels the user can control.
- **Local images and `IfNotPresent`** so the cluster never needs to pull project images from the internet.
- **Memory limits tuned per model**, since the transformers need far more RAM than the CNN and the page.

## Future work

- Horizontal Pod Autoscaler (HPA) and load testing
- Experiment tracking with MLflow
- Monitoring with Prometheus and Grafana
- Authentication and rate limiting before any public deployment
- Verify every catalog entry against the manufacturer's website, then add specs for the remaining cars (best-sellers first) and for electric versions
- Train a small classifier on CLIP image features using labelled car photos, to tell similar models and generations apart better

## Author and license

Built by **Ritik Sharma** ([@Ritik0835](https://github.com/Ritik0835)) as an AI/ML internship project.

The code uses the [MIT License](LICENSE). Model checkpoints, datasets and external photos retain their respective licenses.

### Acknowledgements

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research
- [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), D. Kotzias (2015), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Amazon subset deduplicated and split for evaluation.
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) by Hugging Face
- [ResNet](https://pytorch.org/vision/stable/models/resnet.html) weights from torchvision, trained on ImageNet
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) by OpenAI
- Car specifications and prices in the catalog were compiled from public third-party and manufacturer web pages. They are not official data and may be out of date.
