from torchvision import transforms

# Global training configuration

# Reproducibility
SEED = 1

# Training hyperparameters
EPOCHS = 15
LR = 0.01
MOMENTUM = 0.9

# Dataloader settings
BATCH_SIZE_CUDA = 128
BATCH_SIZE_CPU = 64
NUM_WORKERS = 4
PIN_MEMORY = True

# Model-specific augmentation (applies only to listed models)
# Provide rotation_degrees and jitter=(brightness, contrast, saturation, hue)
AUGMENTATION = {
  'model3': {
    'RandomRotation': {
      'degrees': (-7.2, 7.2),
      'fill': (1,),
    },
    'ColorJitter': (0.12, 0.12, 0.12, 0.12),
  }
}

# Model-specific schedulers
# Example: StepLR with step size as a fraction of total epochs
SCHEDULER = {
  'model3': {
    'type': 'StepLR',
    'step_size_epochs_fraction': 0.5,
    'gamma': 0.1,
  }
}


