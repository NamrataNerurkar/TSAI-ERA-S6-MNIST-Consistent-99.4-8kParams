from __future__ import print_function
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import config
from torchsummary import summary
from tqdm import tqdm

from models.model1 import Net as Net1
from models.model2 import Net as Net2
from models.model3 import Net as Net3

# Simple MNIST training pipeline for three models

# Data transforms
def create_transforms(RandomRotation=None, ColorJitter=None):
  train_tfms = []
  # Optional augmentation (only for specific models)
  if ColorJitter is not None:
    if isinstance(ColorJitter, dict):
      train_tfms.append(transforms.ColorJitter(**ColorJitter))
    else:
      # Expect tuple (brightness, contrast, saturation, hue)
      b, c, s, h = ColorJitter
      train_tfms.append(transforms.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h))

  if RandomRotation is not None:
    # Accept dict config or a prebuilt transform
    if isinstance(RandomRotation, dict):
      degrees = RandomRotation.get('degrees', (-7.2, 7.2))
      fill = RandomRotation.get('fill', (1,))
      train_tfms.append(transforms.RandomRotation(degrees, fill=fill))
    else:
      train_tfms.append(RandomRotation)

  train_tfms.extend([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
  ])
  train_transforms = transforms.Compose(train_tfms)

  test_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
  ])

  return train_transforms, test_transforms

# Datasets
def get_datasets(train_transforms, test_transforms, data_dir='./data'):
  train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=train_transforms)
  test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=test_transforms)
  return train_ds, test_ds

# Device and seed
def get_device_and_seed(seed=None):
  if seed is None:
    seed = config.SEED
  cuda = torch.cuda.is_available()
  torch.manual_seed(seed)
  if cuda:
    torch.cuda.manual_seed(seed)
  device = torch.device("cuda" if cuda else "cpu")
  print(f"Device: {device}")
  return device, cuda

# Dataloaders
def get_dataloaders(train_ds, test_ds, cuda, batch_size_cuda=None, batch_size_cpu=None, num_workers=None, pin_memory=None):
  batch_size_cuda = config.BATCH_SIZE_CUDA if batch_size_cuda is None else batch_size_cuda
  batch_size_cpu = config.BATCH_SIZE_CPU if batch_size_cpu is None else batch_size_cpu
  num_workers = config.NUM_WORKERS if num_workers is None else num_workers
  pin_memory = config.PIN_MEMORY if pin_memory is None else pin_memory
  dataloader_args = dict(shuffle=True, batch_size=batch_size_cuda, num_workers=num_workers, pin_memory=pin_memory) if cuda else dict(shuffle=True, batch_size=batch_size_cpu)
  train_loader = torch.utils.data.DataLoader(train_ds, **dataloader_args)
  test_loader = torch.utils.data.DataLoader(test_ds, **dataloader_args)
  return train_loader, test_loader

# Model summary
def show_model_summary(model, device):
  summary(model, input_size=(1, 28, 28))

# Training
def train_one_epoch(model, device, train_loader, optimizer, epoch):
  model.train()
  pbar = tqdm(train_loader)
  correct = 0
  processed = 0
  running_loss = 0.0

  for batch_idx, (data, target) in enumerate(pbar):
    data, target = data.to(device), target.to(device)

    optimizer.zero_grad()

    y_pred = model(data)

    loss = F.nll_loss(y_pred, target)

    loss.backward()
    optimizer.step()

    running_loss += loss.item() * data.size(0)

    pred = y_pred.argmax(dim=1, keepdim=True)
    correct += pred.eq(target.view_as(pred)).sum().item()
    processed += len(data)

    pbar.set_description(desc=f'Epoch {epoch} Loss={loss.item():.4f} Acc={100*correct/processed:0.2f}')

  epoch_loss = running_loss / processed
  epoch_acc = 100.0 * correct / processed
  return epoch_loss, epoch_acc


def test_one_epoch(model, device, test_loader):
  model.eval()
  test_loss = 0.0
  correct = 0
  total = 0
  with torch.no_grad():
    for data, target in test_loader:
      data, target = data.to(device), target.to(device)
      output = model(data)
      test_loss += F.nll_loss(output, target, reduction='sum').item()
      pred = output.argmax(dim=1, keepdim=True)
      correct += pred.eq(target.view_as(pred)).sum().item()
      total += len(data)

  avg_loss = test_loss / len(test_loader.dataset)
  acc = 100.0 * correct / total
  print(f"\nTest set: Average loss: {avg_loss:.4f}, Accuracy: {correct}/{total} ({acc:.2f}%)\n")
  return avg_loss, acc


def run_training(model, device, train_loader, test_loader, optimizer, epochs=1, scheduler=None):
  history = {
    'train_loss': [],
    'train_acc': [],
    'test_loss': [],
    'test_acc': []
  }

  for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(model, device, train_loader, optimizer, epoch)
    te_loss, te_acc = test_one_epoch(model, device, test_loader)
    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['test_loss'].append(te_loss)
    history['test_acc'].append(te_acc)

    if scheduler is not None:
      scheduler.step()

  return history


def main():
  configs = [
    (Net1, 'model1'),
    (Net2, 'model2'),
    (Net3, 'model3'),
  ]

  epochs = config.EPOCHS
  lr = config.LR
  momentum = config.MOMENTUM

  # Default transforms (no aug)
  train_tfms, test_tfms = create_transforms()
  train_ds, test_ds = get_datasets(train_tfms, test_tfms)
  device, cuda = get_device_and_seed(seed=1)
  train_loader, test_loader = get_dataloaders(train_ds, test_ds, cuda)


  for ctor, name in configs:
    print(f"\n==== Running {name} ====")
    model = ctor().to(device)
    show_model_summary(model, device)
    # Per-model options
    aug_cfg = config.AUGMENTATION.get(name)
    if aug_cfg is not None:
      # Rebuild datasets with augmentation according to config
      aug_train_tfms, _ = create_transforms(RandomRotation=aug_cfg.get('RandomRotation'), ColorJitter=aug_cfg.get('ColorJitter'))
      train_ds, _ = get_datasets(aug_train_tfms, test_tfms)
      train_loader, _ = get_dataloaders(train_ds, test_ds, cuda)

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    scheduler = None
    sched_cfg = config.SCHEDULER.get(name)
    if sched_cfg and sched_cfg.get('type') == 'StepLR':
      step_fraction = sched_cfg.get('step_size_epochs_fraction', 0.5)
      step_size = max(1, int(epochs * step_fraction))
      scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=sched_cfg.get('gamma', 0.1))

    history = run_training(model, device, train_loader, test_loader, optimizer=optimizer, epochs=epochs, scheduler=scheduler)
    print(f"{name}: last epoch train_acc={history['train_acc'][-1]:.2f}%, test_acc={history['test_acc'][-1]:.2f}%")


if __name__ == '__main__':
  # Entry point for script execution
  main()

