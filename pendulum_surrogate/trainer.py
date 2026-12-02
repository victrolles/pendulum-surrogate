from collections.abc import Callable
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .dataset import PendulumDataset
from .model import PendulumModel

def train(dataset_path: str | Path | PendulumDataset,
          model_dir: str | Path = "models",
          hidden_size: int = 64,
          num_hidden_layers: int = 1,
          learning_rate: float = 0.001,
          train_batch_size: int = 64,
          eval_batch_size: int = 64,
          num_epochs: int = 20,
          *,
          seed: int | None = None,
          on_epoch: Callable[[int, float, dict[str, float]], None] | None = None) -> Path:

    if seed is not None:
        torch.manual_seed(seed)
    shuffle_generator = torch.Generator().manual_seed(seed) if seed is not None else None

    # Set the device to GPU if available, otherwise use CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    dataset = dataset_path if isinstance(dataset_path, PendulumDataset) else PendulumDataset(dataset_path)
    print(f"Loaded dataset with {len(dataset)} samples from {dataset_path}")
    if dataset.splits.keys() != {"train", "val_seen", "val_unseen"}:
        raise ValueError("Regenerate this dataset to store train, val_seen and val_unseen partitions.")

    # Create dataloaders
    train_loader = DataLoader(
        Subset(dataset, dataset.splits["train"]),
        batch_size = train_batch_size,
        shuffle = True,
        generator=shuffle_generator,
        prefetch_factor=2,
        num_workers = 4,
        pin_memory = True
    )

    eval_seen_loader = DataLoader(
        Subset(dataset, dataset.splits["val_seen"]),
        batch_size = eval_batch_size,
        shuffle = False,
        prefetch_factor=2,
        num_workers = 4,
        pin_memory = True
    )

    eval_unseen_loader = DataLoader(
        Subset(dataset, dataset.splits["val_unseen"]),
        batch_size = eval_batch_size,
        shuffle = False,
        prefetch_factor=2,
        num_workers = 4,
        pin_memory = True
    )

    # Define the model
    model = PendulumModel(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers
    ).to(device)

    # Define the loss function
    criterion = nn.MSELoss()

    # Define the optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Define the scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )

    # Epoch loop
    for epoch in range(num_epochs):

        # Training loop
        model.train()
        train_loss = 0.0
        for inputs, targets in tqdm(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        # Evaluation loop
        eval_losses = {}
        if (epoch + 1) % 10 == 0 or epoch + 1 == num_epochs:
            model.eval()
            eval_seen_loss = 0.0
            eval_unseen_loss = 0.0
            with torch.no_grad():

                # Evaluate on seen validation set
                for inputs, targets in eval_seen_loader:
                    inputs = inputs.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)

                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    eval_seen_loss += loss.item() * inputs.size(0)

                eval_seen_loss /= len(eval_seen_loader.dataset)
                eval_losses["val_seen"] = eval_seen_loss

                # Evaluate on unseen validation set
                for inputs, targets in eval_unseen_loader:
                    inputs = inputs.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)

                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    eval_unseen_loss += loss.item() * inputs.size(0)

                eval_unseen_loss /= len(eval_unseen_loader.dataset)
                eval_losses["val_unseen"] = eval_unseen_loss
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.8e}, Val Seen Loss: {eval_seen_loss:.8e}, Val Unseen Loss: {eval_unseen_loss:.8e}")
        else:
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.8e}")

        if on_epoch is not None:
            on_epoch(epoch + 1, train_loss, eval_losses)

        scheduler.step()

    # Save the model
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"model_{len(dataset)}.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    return model_path
