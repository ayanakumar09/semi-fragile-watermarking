# Deep Semi-Fragile Watermarking for Image Tamper Detection

A PyTorch project that hides an invisible watermark in an image and uses it to find out whether, and where, the image was later edited. The watermark is meant to survive harmless changes such as JPEG compression, and to break where content has been altered.

It builds on [Zhao et al. (2024)](https://www.sciencedirect.com/science/article/pii/S0925231224003643) and adds three things: a wider set of simulated attacks, channel selection in the decoder, and particle swarm optimisation (PSO) of the training parameters.

[![Open the baseline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayanakumar09/Deep-Semi-Fragile-Watermarking-with-Multi-Tamper-Detection-and-Metaheuristic-Optimization/blob/main/notebooks/baseline_colab.ipynb)

## How it works

```mermaid
flowchart LR
    S[Secret image] --> H[Hiding network<br/>U-Net]
    H -->|α × residual| P((+))
    C[Cover image] --> P
    P --> K[Container image]
    K --> A[Simulated attacks]
    A --> R[Revealing network<br/>residual CNN]
    R --> D[Compare with<br/>original secret]
    D --> M[Tamper mask]
```

1. The **hiding network** turns a secret image into a faint residual, which is added to the cover: `container = clamp(cover + α · residual, 0, 1)`.
2. The **attack module** edits the container during training.
3. The **revealing network** recovers the secret. Where the container was altered, recovery should fail.
4. Pixels where the recovered and original secrets differ by more than a threshold form the **tamper mask**.

The original project diagram is in [docs/images/architecture.png](docs/images/architecture.png).

## What we added to the base method

| Component | What it does | Code |
|---|---|---|
| Multi-tamper attacks | Malicious: noise patch, copy-move, splicing, Telea inpainting. Benign: blur, strong JPEG (quality 10–30), colour shift. | [`attacks.py`](src/semifragile/attacks.py) |
| Channel selection | Scores each decoder channel by how much tampering changes it, `I_c = E[abs(F_clean − F_tampered)]`, and keeps the top 50%. | [`selection.py`](src/semifragile/selection.py) |
| PSO | Searches for the embedding strength α and the two loss weights, balancing image quality against localisation. | [`pso.py`](src/semifragile/pso.py) |

## Getting started

Requires Python 3.10 or later. A GPU is recommended for training.

```bash
git clone https://github.com/ayanakumar09/Deep-Semi-Fragile-Watermarking-with-Multi-Tamper-Detection-and-Metaheuristic-Optimization.git watermarking
cd watermarking
pip install -e ".[data,dev]"
pytest
```

Download 1,000 images from Open Images V6, then train:

```bash
python -c "import fiftyone.zoo as foz; foz.load_zoo_dataset('open-images-v6', split='validation', max_samples=1000)"
python -m semifragile.train --data ~/fiftyone/open-images-v6/validation/data --output outputs/run1
```

This runs warm-up, channel selection, PSO and fine-tuning, then evaluates on held-out images. It writes `model.pt` and `results.json` to the output folder. Use `--no-selection` and `--no-pso` for ablations, and `--help` for every option.

## Results

**Baseline notebook.** Three epochs on 1,000 Open Images photos at 256×256, measured on one batch:

| Recovered-secret PSNR | Recovered-secret SSIM | Tamper IoU |
|---|---|---|
| 9.47 dB | 0.142 | 0.035 |

![Baseline output: cover, container, tampered image, recovered secret and tamper mask](docs/images/baseline_sample.png)

**Extended model.** The original project report gives 45.14 dB PSNR, 0.996 SSIM and 0.061 IoU. The report describes its PSNR as a measure of imperceptibility (container against cover), so it should not be compared with the baseline's recovery PSNR above. The notebook behind these numbers is not in this repository, and they have not been reproduced with the current code.

### Limitations

- **Localisation is weak so far.** An IoU of 0.061 is a small overlap with the true tampered area. `results.json` includes the score of a detector that flags every pixel, as a reference point.
- **The baseline does not train its hiding network to carry the secret.** Its attacks run outside PyTorch's gradient graph, so the reveal loss never reaches that network. The package fixes this with a straight-through estimator.
- **High PSNR alone proves little.** A model that hides nothing also leaves the image unchanged, so image quality, secret recovery and IoU need to be read together.
- **The verifier needs the original secret** to compute the tamper mask.

## About the code

The `semifragile` package is a restructured implementation. The networks come from the baseline notebook, and the three extensions are implemented from the method described in the project report. Two details differ from the report: the PSO objective rescales PSNR to 0–1 so it does not outweigh IoU, and the decoder's last layer no longer ends in a ReLU, which had prevented it from producing dark pixels.

```
src/semifragile/   models, attacks, channel selection, PSO, metrics, training
tests/             unit tests
notebooks/         original baseline notebook with its outputs
docs/images/       figures
```

## Team

Yashaswini Sharma, Kriti Mathur, Sneha Negi and Ayana Kumar

## Reference

Zhao et al. (2024). *Proactive image manipulation detection via deep semi-fragile watermark.* Neurocomputing.
