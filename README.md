# Improving Robustness and Efficiency of Test-Time Adaptation for VLMs

This repository contains the code for my CV806 final project on improving optimization-free test-time adaptation for vision-language models.

The project builds on Test-time Dynamic Adapter (TDA) and studies whether all adaptation updates are useful. We introduce simple confidence- and margin-based filtering strategies, as well as FIFO-based recency-aware memory management, to improve robustness and efficiency.

## Main Ideas

- Selective update admission using prediction confidence
- Selective update admission using top-1/top-2 margin
- Recency-aware memory management using FIFO
- Evaluation under random, class-blocked, and class-imbalanced streams

## Results Summary

Best result on ImageNet-A:

| Method | Accuracy | Update Rate |
|---|---:|---:|
| TDA baseline | 59.59 | 100 |
| FIFO + Conf + Margin | 61.97 | 72 |

This gives a +2.4 percentage point improvement over TDA while using fewer adaptation updates.

## Code Components

Implemented in this project:

- Confidence-based positive-cache admission
- Margin-based positive-cache admission
- FIFO cache eviction
- Update-rate tracking
- Streaming order experiments

Reused components:

- Official TDA implementation
- Pretrained CLIP backbone
- Original OOD benchmark setup


This project builds on:

@article{karmanov2024efficient,
  title={Efficient Test-Time Adaptation of Vision-Language Models},
  author={Karmanov, Adilbek and Guan, Dayan and Lu, Shijian and El Saddik, Abdulmotaleb and Xing, Eric},
  year={2024}
}


## Running Experiments

Example:

```bash
python scripts/run_tda_filtering.py --dataset imagenet-a --filter conf_margin --tau 0.5 --margin 0.4
