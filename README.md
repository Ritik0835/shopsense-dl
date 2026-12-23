# ShopSense: Deep Learning Microservices on Kubernetes

Four PyTorch deep learning models (CNN, transformers, RNN and LSTM) packaged as FastAPI microservices, containerized with Docker and deployed on a local Kubernetes cluster behind one NGINX Ingress, with a small web page to try them all.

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

ShopSense imagines the AI "brain" of an online shop. It does three jobs:

| Job | What it does | Model |
|---|---|---|
| Photo recognition | Identifies the object in a photo | ResNet18 (CNN) + CLIP (transformer) |
| Sales forecasting | Predicts the next days of sales from the last 30 days | RNN and LSTM |
| Review sentiment | Tells whether a review is positive or negative | DistilBERT (transformer) |

The project was built to cover the full path of a deep learning system: training models in PyTorch, serving each one as its own API, packaging them in Docker images, and running them on Kubernetes with health checks, resource limits and a single entry point.

Every model type in the brief is used, each for a task it suits:

- **CNN:** ResNet18 for image recognition (and a Fashion-MNIST CNN trained from scratch, kept in the repo).
- **Transformers:** DistilBERT for sentiment and CLIP for open-vocabulary image matching.
- **RNN and LSTM:** two recurrent models trained on the same forecasting task and compared.

## Demo

<!-- Add a screenshot: save it as docs/demo.png and uncomment the next line -->
<!-- ![ShopSense demo page](docs/demo.png) -->

The demo page is served by the cluster itself at `http://localhost:8080/`:

- **Photo recognition:** upload any photo. ResNet18 suggests its top 5 labels, then CLIP re-scores those labels (plus any extra labels you type) and gives its verdict.
- **Sales forecast:** paste 30 daily sales values (or click "Fill example data"), choose RNN or LSTM, and get a 1 to 7 day forecast.
- **Review sentiment:** type a review and get positive or negative with a confidence score.

## Architecture

```mermaid
flowchart LR
    B[Browser] --> I[NGINX Ingress<br/>localhost:8080]
    I -->|/| UI[ui<br/>static demo page]
    I -->|/resnet| R[resnet<br/>ResNet18 CNN]
    I -->|/clip| C[clip<br/>CLIP ViT-B/32]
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
| Data | Synthetic daily sales, 1,095 days (trend + weekly pattern + yearly pattern + noise, fixed seed) |
| Setup | 30-day input window, predict the next day, hidden size 64, Adam (learning rate 5e-3), 30 epochs |
| Split | 80/20 chronological split, normalized with training statistics only (no leakage from the test period) |

| Model | MAE | RMSE |
|---|---|---|
| Naive baseline (tomorrow = today) | 9.25 | 11.07 |
| RNN | 4.53 | 5.70 |
| **LSTM** | **4.40** | **5.62** |

Both recurrent models cut the naive baseline's error roughly in half. The LSTM is slightly better, but the gap is small: the series is synthetic with noise of standard deviation 5, so an RMSE near 5.6 is close to the best any model can reach. LSTMs usually show a larger advantage on longer windows and messier real data.

![Forecast comparison](forecast/comparison.png)

### 3. Review sentiment: DistilBERT

| | |
|---|---|
| Base model | `distilbert-base-uncased` (Hugging Face) |
| Dataset | IMDB movie reviews (`stanfordnlp/imdb`): 3,000 training and 1,000 test reviews, shuffled |
| Training | AdamW, learning rate 5e-5, batch size 16, max length 128 tokens, 2 epochs, CPU |
| **Test accuracy** | **82.3%** |

The subset and short sequence length keep training practical on a CPU-only laptop. More data, longer sequences and more epochs would raise accuracy.

### 4. ResNet18 (pretrained CNN)

ResNet18 with torchvision's ImageNet weights (`IMAGENET1K_V1`), used as-is for 1,000-class image recognition. The image is preprocessed with the weights' own transform (resize, center crop to 224, normalize). The service returns the top 5 classes with confidences.

### 5. CLIP (pretrained transformer)

`openai/clip-vit-base-patch32`, used for zero-shot image classification: each candidate label is turned into the prompt "a photo of a {label}", and the image is scored against all prompts. Up to 50 labels per request.

## Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch (CPU build), torchvision, Hugging Face Transformers and Datasets |
| Services | FastAPI, Uvicorn, Pydantic |
| Packaging | Docker (shared base image, one image per service) |
| Orchestration | Kubernetes (kind), NGINX Ingress Controller |
| Frontend | Single-file HTML, CSS and JavaScript served by NGINX |
| Workflow | Git with one branch per feature and Conventional Commits |

## Repository structure

```
shopsense-dl/
├── base/          Shared Docker base image (Python + CPU PyTorch + FastAPI)
├── cnn/           Fashion-MNIST CNN: training code and original service (not in the live demo)
├── resnet/        Pretrained ResNet18 service (CNN used in the demo)
├── clip/          CLIP zero-shot image service
├── forecast/      RNN and LSTM: data, training, evaluation, service
├── sentiment/     DistilBERT fine-tuning and service
├── ui/            Demo page and its Dockerfile
├── k8s/           Kubernetes manifests
│   ├── kind/      kind cluster config (maps host port 8080 to the ingress)
│   └── archive/   Manifests for services not used in the live demo
├── requirements.txt
└── README.md
```

Large files are not stored in git: trained weights (`*.pt`), the Hugging Face model folders and the downloaded datasets are created locally by the training and download scripts.

## API reference

All requests go through the ingress at `http://localhost:8080`. Every service also has `GET /health`.

| Service | Method and path | Input | Output |
|---|---|---|---|
| resnet | `POST /resnet/predict` | image file (`file`) | top 5 ImageNet labels with confidences |
| clip | `POST /clip/classify` | image file (`file`), optional `labels` (comma separated, 2 to 50) | top matches among the labels |
| forecast | `POST /forecast/forecast` | JSON: `history` (30 numbers), `model` (`rnn` or `lstm`), `days` (1 to 14) | list of forecast values |
| sentiment | `POST /sentiment/sentiment` | JSON: `text` | `positive` or `negative` with confidence |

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

# Sentiment
curl -X POST localhost:8080/sentiment/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "Great product, totally worth the price!"}'
```

Each service also serves interactive API docs at `/docs` when run on its own.

Multi-day forecasts feed each prediction back in as input, so errors accumulate; treat horizons beyond about 3 days as a rough trend.

## Getting started

### Prerequisites

- Linux, macOS or WSL2 with Python 3.12 or newer
- Docker, [kind](https://kind.sigs.k8s.io/) and `kubectl`
- About 15 GB of free disk space and 8 GB of RAM (CPU only, no GPU needed)

### 1. Clone and set up the environment

```bash
git clone https://github.com/Ritik0835/shopsense-dl.git
cd shopsense-dl
python -m venv .venv
source .venv/bin/activate          # fish shell: source .venv/bin/activate.fish
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Train and download the models

Run these from the repository root. Weights are written next to each service and are not committed to git.

```bash
python cnn/train.py          # Fashion-MNIST CNN (a few minutes)
python forecast/train.py     # RNN and LSTM on the synthetic sales data (a minute or two)
python sentiment/train.py    # DistilBERT fine-tune (slowest step on CPU)
python resnet/download.py    # pretrained ResNet18 weights (about 45 MB)
python clip/download.py      # pretrained CLIP (about 600 MB)
```

### 3. Build the Docker images

```bash
docker build -t shopsense-base ./base        # build this first: the others depend on it
for svc in forecast sentiment resnet clip ui
    docker build -t shopsense-$svc ./$svc
end
```

The loop uses fish syntax. In bash, write it as:

```bash
for svc in forecast sentiment resnet clip ui; do docker build -t shopsense-$svc ./$svc; done
```

Optional: `docker build -t shopsense-cnn ./cnn` if you want the Fashion CNN service as well.

### 4. Create the cluster and load the images

```bash
kind create cluster --name shopsense --config k8s/kind/cluster.yaml
kind load docker-image shopsense-forecast:latest shopsense-sentiment:latest \
  shopsense-resnet:latest shopsense-clip:latest shopsense-ui:latest --name shopsense
```

The images are loaded from your local Docker, so the manifests use `imagePullPolicy: IfNotPresent`.

### 5. Install the ingress controller and deploy

```bash
kubectl apply -f https://kind.sigs.k8s.io/examples/ingress/deploy-ingress-nginx.yaml
kubectl wait --namespace ingress-nginx --for=condition=ready pod \
  --selector=app.kubernetes.io/component=controller --timeout=180s

kubectl apply -f k8s/
kubectl get pods
```

Wait until every pod shows `1/1 Running` (the sentiment and CLIP pods take the longest to load their models).

### 6. Try it

Open **http://localhost:8080/** in a browser, or use the `curl` examples in the [API reference](#api-reference).

### 7. Clean up

```bash
kind delete cluster --name shopsense
```

## Resource limits

Requests and limits are set per Deployment so the whole system fits on a laptop with 8 GB of RAM.

| Service | Memory request / limit | CPU request / limit |
|---|---|---|
| forecast | 256 Mi / 512 Mi | 100m / 500m |
| resnet | 256 Mi / 768 Mi | 100m / 500m |
| sentiment | 768 Mi / 1.5 Gi | 200m / 1000m |
| clip | 1 Gi / 2 Gi | 200m / 1000m |
| ui | 32 Mi / 64 Mi | 25m / 100m |

## Share a public link (optional)

To show the demo to someone else, expose the local ingress with a free Cloudflare quick tunnel:

```bash
cloudflared tunnel --url http://localhost:8080
```

It prints a temporary `trycloudflare.com` address. The link works only while your computer, the cluster and the tunnel are running, and the address changes each time. The services have no authentication, so share the link only for a demo and stop the tunnel afterwards.

## Troubleshooting

| Problem | Fix |
|---|---|
| `load_dataset("imdb")` fails with an invalid repository id error | Use the full name: `load_dataset("stanfordnlp/imdb")` |
| `localhost:8080` gives `Connection reset` or `404` | The ingress controller is not running, or no Ingress exists. Check `kubectl get pods -n ingress-nginx` and `kubectl get ingress` |
| Ingress controller stuck in `ImagePullBackOff` (registry timeout) | Pull the image on your host and load it: `docker pull registry.k8s.io/ingress-nginx/controller:v1.12.1` then `kind load docker-image registry.k8s.io/ingress-nginx/controller:v1.12.1 --name shopsense`, then point the deployment at that tag |
| Pod in `ErrImagePull` for a project image | Load it into the cluster with `kind load docker-image ... --name shopsense` and make sure `imagePullPolicy: IfNotPresent` is set |
| Pod `OOMKilled` | Close other heavy applications, or raise that Deployment's memory limit |
| `address already in use` on port 8080 | Change `hostPort` in `k8s/kind/cluster.yaml` and recreate the cluster |
| Docker build fails with `pull access denied for shopsense-base` | Build the base image first: `docker build -t shopsense-base ./base` |

## Limitations

- **Sales data is synthetic.** The forecasting results show that the models learn trend and seasonality; they say nothing about real shop data. A real CSV can be placed at `data/sales.csv` (with a `sales` column) and used instead.
- **Sentiment was trained on movie reviews**, so accuracy on product reviews will be lower. Training used 3,000 reviews, 128 tokens and 2 epochs because of CPU-only hardware.
- **The Fashion-MNIST CNN only knows 10 classes** and cannot answer "none of these", so it forces every image into one of them. It was trained on tiny, clean, grayscale dataset images and performs poorly on real photos. This is why the demo uses pretrained models for recognition.
- **ResNet18 has a fixed 1,000-class vocabulary** and no exact label for many everyday items (for example "plastic chair"). Its top-5 list is a guide, not a guarantee.
- **CLIP only chooses among the labels it is given**, and similar categories (for example sandal and flip-flop) can be confused. Treat low confidence as a guess.
- **Single-node, local cluster.** There is no authentication, TLS, autoscaling or persistent storage, and the public link depends on a temporary tunnel.

## Design decisions and lessons learned

- **One service per model** instead of one big app: independent images and limits, and a failing model cannot take down the others.
- **A shared base image** keeps the heavy PyTorch layer stored once and speeds up rebuilds.
- **Chronological split and train-only normalization** for the forecasting data, to avoid leaking information from the test period. A naive baseline is reported so the models' numbers have context.
- **Custom model vs pretrained model, compared honestly.** The from-scratch CNN scores 91% on its own dataset yet fails on real photos; pretrained models handle real photos. Seeing that gap was the main lesson of the image part.
- **Hybrid CNN + transformer pipeline** instead of a single model: the CNN narrows the options and the transformer re-scores them with text labels the user can control.
- **Local images and `IfNotPresent`** so the cluster never needs to pull project images from the internet.
- **Memory limits tuned per model**, since the transformers need far more RAM than the CNN and the page.

## Future work

- Horizontal Pod Autoscaler (HPA) and load testing
- Experiment tracking with MLflow
- Monitoring with Prometheus and Grafana
- Replace the synthetic sales series with a real dataset and compare the models again
- Fine-tune the sentiment model on product reviews
- CI pipeline to build and test the images on every push
- Authentication and rate limiting before any public deployment

## Author and license

Built by **Ritik Sharma** ([@Ritik0835](https://github.com/Ritik0835)) as an AI/ML internship project.

Released under the MIT License. Add a `LICENSE` file to the repository root to make it official.

### Acknowledgements

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research
- [IMDB reviews dataset](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al.)
- [DistilBERT](https://huggingface.co/distilbert-base-uncased) by Hugging Face
- [ResNet](https://pytorch.org/vision/stable/models/resnet.html) weights from torchvision, trained on ImageNet
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) by OpenAI
