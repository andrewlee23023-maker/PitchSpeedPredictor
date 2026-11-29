# PitchSpeedPredictor

Predicts baseball pitch speed from biomechanics using a PyTorch neural network trained on the [OpenBiomechanics Project](https://github.com/drivelineresearch/openbiomechanics) point-of-interest metrics.

## Method
- Data: `poi_metrics.csv` (403 pitches) from the OpenBiomechanics Project
- Inputs: 76 standardized biomechanical features
- Model: MLP (76 → 256 → 128 → 1) with batch norm, ELU, and dropout; MSE loss, SGD, 2000 epochs
- Split: 80/20 train/test
- Metric: mean absolute error on held-out pitches (mph), computed in the notebook

## Findings
Feature-weight analysis (see `Pitch Speed Predictor Weights.png`) points to rate of force development in the rear and front legs as the largest drivers, followed by torso axial rotation at maximum external rotation, shoulder horizontal abduction at foot plant, and glove-side shoulder abduction at foot plant. This agrees with common velocity-training practice, which emphasizes force production and rotational power.

## Roadmap
Planned next steps, to be compared against this baseline on the same split:
- [ ] Add athlete metadata (e.g. height, weight, age) as inputs
- [ ] Add features from the full-signal biomechanics data, not only point-of-interest summaries
- [ ] Compare against gradient-boosted trees and ridge regression baselines
- [ ] Use cross-validation and report error with confidence intervals (403 pitches is small)
- [ ] Group the split by pitcher so the same athlete never appears in both train and test

## Run it
Open `Pitch_Speed_Predictor.ipynb` in Jupyter or Colab. The data loads directly from the OpenBiomechanics GitHub repository.

## Citation
Wasserberger KW, Brady AC, Besky DM, Jones BR, Boddy KJ. The OpenBiomechanics Project: The open source initiative for anonymized, elite-level athletic motion capture data. (2022).
