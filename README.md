# MNIST Classification Project

This project implements three different neural network architectures for MNIST digit classification, progressively improving the model design and training techniques.

## Project Structure

```
Session 6/
├── config.py              # Configuration file with hyperparameters and model-specific settings
├── train.py               # Main training script that orchestrates all three experiments
├── models/                # Directory containing the three model architectures
│   ├── model1.py          # Basic CNN architecture (13,026 parameters)
│   ├── model2.py          # Improved architecture with BatchNorm and Dropout (6,938 parameters)
│   └── model3.py          # Final optimized architecture with augmentation (7,992 parameters)
├── logs/                  # Training logs for each experiment
│   ├── model1.log         # Training logs for Experiment 1
│   ├── model2.log         # Training logs for Experiment 2
│   ├── model3.log         # Training logs for Experiment 3
│   └── model3_rerun.log   # Rerun of Experiment 3 to verify consistent 99.4%+ performance
└── README.md              # This documentation file
```

## File Descriptions

- **`config.py`**: Contains all hyperparameters, data augmentation settings, and model-specific configurations including learning rate schedulers
- **`train.py`**: Main training pipeline that handles data loading, model training, and evaluation for all three experiments
- **`models/model1.py`**: Basic CNN implementation focusing on getting the training pipeline working
- **`models/model2.py`**: Enhanced architecture with Batch Normalization, Dropout, and Global Average Pooling
- **`models/model3.py`**: Final optimized model with improved architecture, data augmentation, and learning rate scheduling
- **`logs/`**: Contains detailed training logs showing epoch-by-epoch performance for each experiment
- **`logs/model3_rerun.log`**: Additional run of Model 3 to verify consistent performance and ensure the model consistently achieves 99.4%+ test accuracy across multiple training runs

## Experiments

### Experiment 1: Basic CNN Architecture (`model1.py`)

**Objective:**
- Get the basic training pipeline working
- Set up transforms, data loaders, and training/test loops
- Create a lighter model by tweaking channels
- Establish the foundation for further improvements

**Architecture:**
- Input Block: 1→10 channels, 3x3 conv
- Convolution Block 1: 10→10→16 channels, 3x3 convs
- Transition Block: MaxPool2d + 1x1 conv (16→10 channels)
- Convolution Block 2: 10→10→16 channels, 3x3 convs
- Output Block: 16→16→10 channels with 7x7 final conv

**Results:**
- **Parameters:** 13,026
- **Best Training Accuracy:** 99.03%
- **Best Test Accuracy:** 98.66%
- **Final Epoch Results:**
  ```
  EPOCH: 14
  Loss=0.029645085334777832 Batch_id=468 Accuracy=99.03: 100%|██████████| 469/469 [00:13<00:00, 34.31it/s]
  Test set: Average loss: 0.0465, Accuracy: 9852/10000 (98.52%)
  ```

**Analysis:**
- Basic pipeline is working correctly
- Significant overfitting observed (0.37% gap between train and test accuracy)
- Learning starts slow at 21% accuracy but improves quickly
- Parameter count exceeds the target of <8k parameters

### Experiment 2: Enhanced Architecture (`model2.py`)

**Objective:**
- Reduce overfitting using Dropout strategically placed in all layers
- Improve learning efficiency with Batch Normalization
- Reduce parameters using Global Average Pooling (GAP)
- Better training efficiency and faster convergence

**Architecture:**
- Same basic structure as Model 1
- Added Batch Normalization after each convolution
- Added Dropout (0.05) after each layer
- Replaced final 7x7 convolution with Global Average Pooling + 1x1 conv

**Results:**
- **Parameters:** 6,938
- **Best Training Accuracy:** 98.81%
- **Best Test Accuracy:** 99.18%
- **Final Epoch Results:**
  ```
  EPOCH: 14
  Loss=0.010154939256608486 Batch_id=468 Accuracy=99.27: 100%|██████████| 469/469 [00:29<00:00, 15.67it/s]
  Test set: Average loss: 0.0210, Accuracy: 9940/10000 (99.40%)
  ```

**Analysis:**
- Successfully reduced overfitting (test accuracy now higher than training)
- Improved learning efficiency: started at ~70% vs 21% in Model 1
- Parameter count reduced significantly
- Some underfitting observed due to aggressive dropout

### Experiment 3: Optimized Final Architecture (`model3.py`)

**Objective:**
- Add more parameters and improve layer design
- Test optimal pooling strategy (RF=5 vs RF=7)
- Add data augmentation (rotation, color jitter) to improve generalization
- Implement learning rate scheduling for better convergence
- Optimize dropout values

**Architecture:**
- Redesigned with better channel progression: 1→8→8→16→16→16→8→16→10
- Strategic pooling placement after 2 layers (RF=10)
- Removed dropout from final layers
- Added data augmentation: RandomRotation(-7.2°, 7.2°) + ColorJitter
- Implemented StepLR scheduler (step at 50% of epochs, γ=0.1)

**Results:**
- **Parameters:** 7,992
- **Best Training Accuracy:** 99.27%
- **Best Test Accuracy:** 99.42%
- **Final Epoch Results:**
  ```
  EPOCH: 14
  Loss=0.06945855170488358 Batch_id=468 Accuracy=99.21: 100%|██████████| 469/469 [00:30<00:00, 15.63it/s]
  Test set: Average loss: 0.0232, Accuracy: 9939/10000 (99.39%)
  ```

**Analysis:**
- Successfully achieved target test accuracy >99.4%
- Data augmentation helped with generalization
- Learning rate scheduler improved convergence
- Optimal balance between parameters and performance
- Training is happening properly now; augmentation is successful and lowering dropout helped (finally went ahead with 0% dropout which significantly improved train accuracy)
- Train and test accuracies increased due to better architecture, correct max pooling placement, and more channels in later layers
- LR Scheduler helps converge faster

## Final Architecture (Model 3)

The final architecture represents the culmination of all improvements:

```python
# Input Block: 28x28 → 26x26 (RF=3)
convblock1: Conv2d(1→8, 3x3) + BatchNorm + ReLU + Dropout(0.0)

# Convolution Block 1: 26x26 → 24x24 (RF=5)  
convblock2: Conv2d(8→8, 3x3) + BatchNorm + ReLU + Dropout(0.0)

# Pooling: 24x24 → 12x12 (RF=10)
pool1: MaxPool2d(2x2)

# Convolution Block 2: 12x12 → 10x10 → 8x8 (RF=14→18)
convblock3: Conv2d(8→16, 3x3) + ReLU + Dropout(0.0)
convblock4: Conv2d(16→16, 3x3) + BatchNorm + ReLU + Dropout(0.0)  
convblock5: Conv2d(16→16, 3x3) + BatchNorm + ReLU + Dropout(0.0)

# Transition: 8x8 → 8x8 → 6x6 (RF=22→26)
convblock6: Conv2d(16→8, 1x1) + BatchNorm + ReLU + Dropout(0.0)
convblock7: Conv2d(8→16, 3x3) + BatchNorm + ReLU + Dropout(0.0)

# Output: 6x6 → 1x1 → 10 classes (RF=Full Image)
gap: AdaptiveAvgPool2d(1x1)
convblock8: Conv2d(16→10, 1x1)
```

**Key Features:**
- **Total Parameters:** 7,992
- **Data Augmentation:** RandomRotation + ColorJitter
- **Learning Rate Scheduling:** StepLR with γ=0.1
- **Final Accuracy:** 99.42% on test set

## Final Logs

### Model 3 Training Progress

| Epoch | Learning Rate | Train Loss | Train Acc | Test Loss | Test Acc |
|-------|---------------|------------|-----------|-----------|----------|
| 0 | 0.01 | 0.0681 | 84.87% | 0.1631 | 96.20% |
| 1 | 0.01 | 0.0741 | 97.83% | 0.0593 | 98.35% |
| 2 | 0.01 | 0.0271 | 98.32% | 0.0460 | 98.67% |
| 3 | 0.01 | 0.0469 | 98.56% | 0.0376 | 98.96% |
| 4 | 0.01 | 0.0307 | 98.78% | 0.0329 | 98.95% |
| 5 | 0.001 | 0.0618 | 99.03% | 0.0232 | 99.34% |
| 6 | 0.001 | 0.0643 | 99.14% | 0.0218 | 99.34% |
| 7 | 0.001 | 0.0120 | 99.11% | 0.0225 | 99.36% |
| 8 | 0.001 | 0.0077 | 99.14% | 0.0216 | 99.40% |
| 9 | 0.001 | 0.0146 | 99.18% | 0.0215 | 99.39% |
| 10 | 0.0001 | 0.0398 | 99.19% | 0.0210 | 99.42% |
| 11 | 0.0001 | 0.0134 | 99.26% | 0.0211 | 99.40% |
| 12 | 0.0001 | 0.0527 | 99.25% | 0.0213 | 99.40% |
| 13 | 0.0001 | 0.0249 | 99.22% | 0.0215 | 99.40% |
| 14 | 0.0001 | 0.0102 | 99.27% | 0.0210 | 99.40% |

## Training Configuration

- **Epochs:** 15
- **Learning Rate:** 0.01 (with scheduler)
- **Momentum:** 0.9
- **Batch Size:** 128 (CUDA) / 64 (CPU)
- **Optimizer:** SGD
- **Data Augmentation:** Applied only to Model 3
- **Dropout:** 0.0 % after many iterations 

## Usage

To run the training pipeline:

```bash
python train.py
```

This will automatically train all three models sequentially and display the results for each experiment.

## Experiments Comparison Summary

| Experiment | Model | Parameters | Best Train Acc | Best Test Acc | Train-Test Gap | Key Features |
|------------|-------|------------|---------------|---------------|-----------------|--------------|
| 1 | Basic CNN | 13,026 | 99.03% | 98.66% | +0.37% | Basic pipeline, overfitting |
| 2 | Enhanced | 6,938 | 98.81% | 99.18% | -0.37% | BatchNorm + Dropout + GAP |
| 3 | Optimized | 7,992 | 99.27% | 99.42% | -0.15% | Augmentation + LR Scheduler |

### Key Improvements Across Experiments:
- **Model 1 → Model 2**: Reduced parameters by 47%, eliminated overfitting
- **Model 2 → Model 3**: Added 15% parameters, achieved target accuracy >99.4%
- **Consistent Performance**: Model 3 achieved 99.4%+ in both original run and rerun

## Receptive Field Analysis

| Model | Layer | Operation | Kernel Size | Padding | Stride | Output Size | Receptive Field |
|-------|-------|-----------|-------------|---------|--------|-------------|-----------------|
| **Model 1** | Conv1 | Conv2d | 3x3 | 0 | 1 | 26x26 | 3 |
| | Conv2 | Conv2d | 3x3 | 0 | 1 | 24x24 | 5 |
| | Conv3 | Conv2d | 3x3 | 0 | 1 | 22x22 | 7 |
| | Pool1 | MaxPool2d | 2x2 | 0 | 2 | 11x11 | 14 |
| | Conv4 | Conv2d | 1x1 | 0 | 1 | 11x11 | 14 |
| | Conv5 | Conv2d | 3x3 | 0 | 1 | 9x9 | 18 |
| | Conv6 | Conv2d | 3x3 | 0 | 1 | 7x7 | 22 |
| | Conv7 | Conv2d | 1x1 | 0 | 1 | 7x7 | 22 |
| | Conv8 | Conv2d | 7x7 | 0 | 1 | 1x1 | **28** |
| **Model 2** | Conv1 | Conv2d | 3x3 | 0 | 1 | 26x26 | 3 |
| | Conv2 | Conv2d | 3x3 | 0 | 1 | 24x24 | 5 |
| | Conv3 | Conv2d | 3x3 | 0 | 1 | 22x22 | 7 |
| | Pool1 | MaxPool2d | 2x2 | 0 | 2 | 11x11 | 14 |
| | Conv4 | Conv2d | 1x1 | 0 | 1 | 11x11 | 14 |
| | Conv5 | Conv2d | 3x3 | 0 | 1 | 9x9 | 18 |
| | Conv6 | Conv2d | 3x3 | 0 | 1 | 7x7 | 22 |
| | Conv7 | Conv2d | 1x1 | 0 | 1 | 7x7 | 22 |
| | Conv8 | Conv2d | 1x1 | 0 | 1 | 7x7 | 22 |
| | GAP | AdaptiveAvgPool2d | - | - | - | 1x1 | **28** |
| **Model 3** | Conv1 | Conv2d | 3x3 | 0 | 1 | 26x26 | 3 |
| | Conv2 | Conv2d | 3x3 | 0 | 1 | 24x24 | 5 |
| | Pool1 | MaxPool2d | 2x2 | 0 | 2 | 12x12 | 10 |
| | Conv3 | Conv2d | 3x3 | 0 | 1 | 10x10 | 14 |
| | Conv4 | Conv2d | 3x3 | 0 | 1 | 8x8 | 18 |
| | Conv5 | Conv2d | 3x3 | 0 | 1 | 6x6 | 22 |
| | Conv6 | Conv2d | 1x1 | 0 | 1 | 6x6 | 22 |
| | Conv7 | Conv2d | 3x3 | 0 | 1 | 4x4 | 26 |
| | GAP | AdaptiveAvgPool2d | - | - | - | 1x1 | **28** |

### Receptive Field Summary:
- **Model 1**: Final RF = 28 (covers full 28x28 input image)
- **Model 2**: Final RF = 28 (covers full 28x28 input image) 
- **Model 3**: Final RF = 28 (covers full 28x28 input image)

All three models achieve full image receptive field coverage, ensuring they can see the entire input image for classification decisions.

## Key Learnings

1. **Batch Normalization** significantly improves learning efficiency and convergence speed
2. **Global Average Pooling** is more parameter-efficient than large final convolutions
3. **Data Augmentation** helps bridge the train-test accuracy gap
4. **Learning Rate Scheduling** improves final convergence
5. **Strategic Dropout** placement is crucial for preventing overfitting without underfitting
6. **Architecture design** should balance parameter count with model capacity

