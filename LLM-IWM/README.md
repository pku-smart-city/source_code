# One-step place-transition model for next-POI prediction

This repository contains the training and scoring code for the reported model. The model reads the user and the last five observed check-ins. It does not receive a hypothesized next intent. The ranking score is an entropy-weighted sum of personal visit frequency and the model place distribution. A departure count can be added outside the network. The reported score does not use a language-model term or a distance penalty.

## What is not in this repository

- The Foursquare check-in files. They are a public dataset and are not redistributed here. See `data/README.md`.
- Trained weights.
- Qwen2.5-32B weights. The reported score does not load that model. The language-model ablation needs a local copy, set with `LLM_IWM_QWEN`.
- Cached language-model replies. Those replies are generated from recent check-in categories and times, and they stay on the machine that produces them.
- GETNext source code. GETNext is a separate project: https://github.com/songyangco/GETNext

## Setup

```
pip install -r requirements.txt
```

Place the check-in splits as described in `data/README.md`. Use one visible GPU. The scripts set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and, unless you set it yourself, `CUDA_VISIBLE_DEVICES=0`.

## Reported model

```
python scripts/train_reported.py --city nyc --seed 0
python scripts/score_reported.py --city nyc --weights checkpoints/nyc/no_intent_input/seed0/dual_stream_wm_weights.pth
```

Repeat with `--city tky` and seeds 0 through 4. Training uses AdamW, learning rate 0.001, batch size 128, at most 50 epochs, and patience 10 on the validation loss. The full place vocabulary is ranked. A tie does not count as a top-1 hit.

`scripts/score_reported.py` prints visit frequency, the one-step model, and the same score after the departure count.

## Other settings in the paper

The same scripts accept another `--ablation` value already implemented in `models/LLMiwm.py`, including the model that concatenates a next-intent embedding. The default `main.py` evaluation still contains the older full score, which can add a language-model term and a distance penalty. That score is not the reported system. Running it without a local Qwen directory fails when the language-model term is requested.

## License

This directory is part of https://github.com/pku-smart-city/source_code. Use of the code follows the license at the root of that repository.
