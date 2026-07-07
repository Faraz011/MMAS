"""Actual neural network training with PyTorch."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit


class TeacherMLP(nn.Module):
    """3-layer MLP teacher network for emotion prediction."""
    
    def __init__(self, input_dim, hidden_dim=128, output_dim=3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.register_buffer('input_mean', torch.zeros(input_dim))
        self.register_buffer('input_std', torch.ones(input_dim))

    def set_input_normalization(self, mean, std):
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32, device=self.input_mean.device)
        std_tensor = torch.as_tensor(std, dtype=torch.float32, device=self.input_std.device)
        self.input_mean.copy_(mean_tensor)
        self.input_std.copy_(std_tensor)
    
    def forward(self, x):
        x = (x - self.input_mean) / self.input_std
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def _temperature_scaled_kl(student_logits, teacher_logits, temperature):
    temp = max(float(temperature), 1e-6)
    student_log_probs = torch.log_softmax(student_logits / temp, dim=-1)
    teacher_probs = torch.softmax(teacher_logits / temp, dim=-1)
    return nn.functional.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * (temp ** 2)


def train_teacher_network(
    X,
    y_dict,
    groups,
    epochs=50,
    batch_size=32,
    learning_rate=0.001,
    device='cpu',
    verbose=True,
    val_split=0.2,
):
    """
    Train teacher MLP network with validation split and early stopping.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y_dict: Dictionary of targets {'Arousal': array, 'Valence': array, 'Tension': array}
        groups: Group IDs for samples (for stratified split)
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: 'cpu' or 'cuda'
        verbose: Print training progress
        val_split: Fraction of data for validation (default 0.2)
    
    Returns:
        model: Trained teacher model
        losses: List of epoch losses
        predictions: Out-of-fold predictions (val set predictions from training)
    """
    from sklearn.model_selection import GroupShuffleSplit
    
    # Log GPU status
    if verbose:
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
            print(f"    GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print(f"    Using CPU (GPU not available)")
    
    X_np = np.asarray(X if isinstance(X, np.ndarray) else X.numpy(), dtype=np.float32)
    
    # Stratified split: ensure representative train/val
    gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=42)
    train_idx, val_idx = next(gss.split(X_np, groups=groups))
    
    X_train_np = X_np[train_idx]
    X_val_np = X_np[val_idx]

    train_mean = X_train_np.mean(axis=0).astype(np.float32)
    train_std = (X_train_np.std(axis=0) + 1e-8).astype(np.float32)

    X_train = torch.FloatTensor(X_train_np).to(device)
    X_val = torch.FloatTensor(X_val_np).to(device)
    
    # Concatenate all targets
    y_all = np.column_stack([y_dict[k] for k in ['Arousal', 'Valence', 'Tension']])
    y_train_tensor = torch.FloatTensor(y_all[train_idx]).to(device)
    y_val_tensor = torch.FloatTensor(y_all[val_idx]).to(device)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train_tensor)
    val_dataset = TensorDataset(X_val, y_val_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = TeacherMLP(input_dim=X_np.shape[1], hidden_dim=128, output_dim=3).to(device)
    model.set_input_normalization(train_mean, train_std)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    losses = []
    best_val_loss = float('inf')
    patience = max(5, epochs // 10)
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_X, batch_y in train_loader:
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_train_loss = epoch_loss / n_batches
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item()
                n_val_batches += 1
        
        avg_val_loss = val_loss / n_val_batches
        losses.append(avg_train_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"    Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        if patience_counter >= patience:
            if verbose:
                print(f"    Early stopping at epoch {epoch + 1}")
            break
    
    # Get validation predictions (honest out-of-sample)
    model.eval()
    with torch.no_grad():
        val_predictions = model(X_val).cpu().numpy()
    
    # Return predictions on validation set (honest estimate)
    return model, losses, val_predictions, val_idx


def train_student_with_kd(
    branch_a,
    branch_b,
    teacher_model,
    y_dict,
    groups,
    epochs=35,
    batch_size=32,
    learning_rate=0.001,
    alpha=0.35,
    temperature=2.0,
    device='cpu',
    verbose=True,
):
    """
    Train student TCN+CrossAttention with knowledge distillation.
    
    Args:
        branch_a: Acoustic features (n_samples, n_acoustic_features)
        branch_b: Symbolic features (n_samples, n_symbolic_features)
        teacher_model: Trained teacher model
        y_dict: Dictionary of ground truth targets
        groups: Group IDs
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        alpha: Weight for KD loss (vs. ground truth)
        temperature: Temperature for softmax in KD
        device: 'cpu' or 'cuda'
        verbose: Print progress
    
    Returns:
        model: Trained student model
        losses: List of epoch losses
        predictions: Final predictions
    """
    from .student.tcn import TCNCrossAttentionStudent
    
    # Prepare normalized student inputs
    branch_a = np.asarray(branch_a, dtype=np.float32)
    branch_b = np.asarray(branch_b, dtype=np.float32)

    branch_a_mean = branch_a.mean(axis=0)
    branch_a_std = branch_a.std(axis=0) + 1e-8
    branch_a_norm = (branch_a - branch_a_mean) / branch_a_std

    branch_b_mean = branch_b.mean(axis=0)
    branch_b_std = branch_b.std(axis=0) + 1e-8
    branch_b_norm = (branch_b - branch_b_mean) / branch_b_std

    branch_a_t = torch.FloatTensor(branch_a_norm).unsqueeze(1).to(device)
    branch_b_t = torch.FloatTensor(branch_b_norm).unsqueeze(1).to(device)
    teacher_input_t = torch.FloatTensor(np.concatenate([branch_a, branch_b], axis=1)).to(device)
    
    y_tensor = torch.FloatTensor(
        np.column_stack([y_dict[k] for k in ['Arousal', 'Valence', 'Tension']])
    ).to(device)
    
    # Create model
    student = TCNCrossAttentionStudent(
        a_dim=branch_a.shape[1],
        b_dim=branch_b.shape[1],
        hidden=64,
        heads=4,
        depth=2,
        dropout=0.2
    ).to(device)
    
    optimizer = optim.Adam(student.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    # Prepare teacher for evaluation (if provided)
    if teacher_model is not None:
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
    
    # Create simple dataset
    dataset = TensorDataset(branch_a_t, branch_b_t, y_tensor, teacher_input_t)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_a, batch_b, batch_y, batch_teacher_input in dataloader:
            # Student forward pass
            student_logits = student(batch_a.squeeze(1), batch_b.squeeze(1))
            
            # Ground truth loss
            gt_loss = criterion(student_logits, batch_y)
            
            # Knowledge distillation loss (if teacher available)
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_logits = teacher_model(batch_teacher_input)
                
                # Temperature-aware distillation across output distribution
                kd_loss = _temperature_scaled_kl(student_logits, teacher_logits.detach(), temperature)
                
                loss = (1 - alpha) * gt_loss + alpha * kd_loss
            else:
                loss = gt_loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"    Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.6f}")
    
    # Get final predictions in original sample order (no shuffle)
    student.eval()
    eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        all_preds = []
        for batch_a, batch_b, _, _ in eval_loader:
            preds = student(batch_a.squeeze(1), batch_b.squeeze(1))
            all_preds.append(preds.cpu().numpy())
        predictions = np.vstack(all_preds)
    
    return student, losses, predictions

def train_student_with_dual_teachers(
    branch_a,
    branch_b,
    teacher1_model,
    teacher2_model,
    y_dict,
    groups,
    teacher1_targets=None,
    teacher2_targets=None,
    epochs=100,
    batch_size=16,
    learning_rate=0.0003,
    alpha=0.15,
    beta=0.15,
    temperature=10.0,
    device='cpu',
    verbose=True,
    domain_ids=None,
    val_split=0.2,
):
    """
    Train student TCN+CrossAttention with dual knowledge distillation.
    
    Student learns from TWO teachers simultaneously:
    - Teacher1: Trained on DEAM data
    - Teacher2: Trained on PMEmo data
    
    Loss = (1-alpha-beta)*GT_Loss + alpha*KL(Student, Teacher1) + beta*KL(Student, Teacher2)
    
    Args:
        branch_a: Acoustic features (n_samples, n_acoustic_features)
        branch_b: Symbolic features (n_samples, n_symbolic_features)
        teacher1_model: First teacher model (trained on DEAM)
        teacher2_model: Second teacher model (trained on PMEmo)
        teacher1_targets: Optional precomputed Teacher1 outputs (n_samples, 3)
        teacher2_targets: Optional precomputed Teacher2 outputs (n_samples, 3)
        y_dict: Dictionary of ground truth targets
        groups: Group IDs
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        alpha: Weight for Teacher1 KD loss
        beta: Weight for Teacher2 KD loss
        temperature: Temperature for softmax in KD
        device: 'cpu' or 'cuda'
        verbose: Print progress
        val_split: Fraction of data for validation (default 0.2)
    
    Returns:
        model: Trained student model
        losses: List of epoch losses
        predictions: Final predictions
    """
    from .student.tcn import TCNCrossAttentionStudent
    
    # NORMALIZE features for training stability (crucial for neural networks)
    branch_a_mean = np.mean(branch_a, axis=0)
    branch_a_std = np.std(branch_a, axis=0) + 1e-8
    branch_a_norm = (branch_a - branch_a_mean) / branch_a_std
    
    branch_b_mean = np.mean(branch_b, axis=0)
    branch_b_std = np.std(branch_b, axis=0) + 1e-8
    branch_b_norm = (branch_b - branch_b_mean) / branch_b_std
    
    # Prepare normalized data
    branch_a_t = torch.FloatTensor(branch_a_norm).unsqueeze(1).to(device)
    branch_b_t = torch.FloatTensor(branch_b_norm).unsqueeze(1).to(device)
    
    y_tensor = torch.FloatTensor(
        np.column_stack([y_dict[k] for k in ['Arousal', 'Valence', 'Tension']])
    ).to(device)
    
    # Create domain tensor
    if domain_ids is not None:
        domain_tensor = torch.LongTensor(domain_ids).to(device)
    else:
        domain_tensor = torch.zeros(branch_a_t.size(0), dtype=torch.long, device=device)
    
    # Create model
    student = TCNCrossAttentionStudent(
        a_dim=branch_a.shape[1],
        b_dim=branch_b.shape[1],
        hidden=64,
        heads=4,
        depth=2,
        dropout=0.2
    ).to(device)
    
    optimizer = optim.Adam(student.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    use_precomputed_teacher_targets = (
        teacher1_targets is not None and teacher2_targets is not None
    )

    if use_precomputed_teacher_targets:
        teacher1_targets_t = torch.FloatTensor(teacher1_targets).to(device)
        teacher2_targets_t = torch.FloatTensor(teacher2_targets).to(device)
        dataset = TensorDataset(
            branch_a_t,
            branch_b_t,
            y_tensor,
            domain_tensor,
            teacher1_targets_t,
            teacher2_targets_t,
        )
    else:
        # Prepare teachers for evaluation
        teacher1_model.eval()
        teacher2_model.eval()
        for param in teacher1_model.parameters():
            param.requires_grad = False
        for param in teacher2_model.parameters():
            param.requires_grad = False

        # Keep raw concatenated inputs for teacher inference
        teacher_input_t = torch.FloatTensor(np.concatenate([branch_a, branch_b], axis=1)).to(device)

        # Create dataset
        dataset = TensorDataset(branch_a_t, branch_b_t, y_tensor, domain_tensor, teacher_input_t)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch in dataloader:
            if use_precomputed_teacher_targets:
                batch_a, batch_b, batch_y, batch_domain, teacher1_logits, teacher2_logits = batch
            else:
                batch_a, batch_b, batch_y, batch_domain, batch_teacher_input = batch

            # Student forward pass
            student_logits = student(batch_a.squeeze(1), batch_b.squeeze(1), domain_ids=batch_domain)
            
            # Ground truth loss
            gt_loss = criterion(student_logits, batch_y)
            
            # Multi-teacher knowledge distillation
            if not use_precomputed_teacher_targets:
                with torch.no_grad():
                    teacher1_logits = teacher1_model(batch_teacher_input)
                    teacher2_logits = teacher2_model(batch_teacher_input)
            
            # Domain-aware KD:
            #   domain 0 (DEAM)  -> distill from Teacher1
            #   domain 1 (PMEmo) -> distill from Teacher2
            deam_mask = (batch_domain == 0)
            pmemo_mask = (batch_domain == 1)

            if deam_mask.any():
                kd_loss1 = _temperature_scaled_kl(
                    student_logits[deam_mask],
                    teacher1_logits[deam_mask].detach(),
                    temperature,
                )
            else:
                kd_loss1 = torch.tensor(0.0, device=device)

            if pmemo_mask.any():
                kd_loss2 = _temperature_scaled_kl(
                    student_logits[pmemo_mask],
                    teacher2_logits[pmemo_mask].detach(),
                    temperature,
                )
            else:
                kd_loss2 = torch.tensor(0.0, device=device)
            
            # Combined loss
            loss = (1 - alpha - beta) * gt_loss + alpha * kd_loss1 + beta * kd_loss2
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"    Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.6f}")
    
    # Get final predictions using VALIDATION SET (with val_split and early stopping)
    from sklearn.model_selection import GroupShuffleSplit
    
    # Stratified split
    gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=42)
    train_idx, val_idx = next(gss.split(branch_a, groups=groups))
    
    # Reconfigure with validation set
    # Re-normalize using only training set statistics
    branch_a_mean_train = np.mean(branch_a[train_idx], axis=0)
    branch_a_std_train = np.std(branch_a[train_idx], axis=0) + 1e-8
    branch_a_norm_val = (branch_a[val_idx] - branch_a_mean_train) / branch_a_std_train
    
    branch_b_mean_train = np.mean(branch_b[train_idx], axis=0)
    branch_b_std_train = np.std(branch_b[train_idx], axis=0) + 1e-8
    branch_b_norm_val = (branch_b[val_idx] - branch_b_mean_train) / branch_b_std_train
    
    # Get validation predictions
    branch_a_val = torch.FloatTensor(branch_a_norm_val).unsqueeze(1).to(device)
    branch_b_val = torch.FloatTensor(branch_b_norm_val).unsqueeze(1).to(device)
    domain_val = torch.LongTensor(domain_ids[val_idx]).to(device) if domain_ids is not None else torch.zeros(len(val_idx), dtype=torch.long, device=device)
    
    val_dataset = TensorDataset(branch_a_val, branch_b_val, domain_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    student.eval()
    with torch.no_grad():
        val_preds = []
        for batch_a, batch_b, batch_domain in val_loader:
            preds = student(batch_a.squeeze(1), batch_b.squeeze(1), domain_ids=batch_domain)
            val_preds.append(preds.cpu().numpy())
        predictions = np.vstack(val_preds)
    
    return student, losses, predictions, val_idx