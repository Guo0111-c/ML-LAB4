import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns

torch.manual_seed(42)

print("="*80)
print("TASK 1: Comparing Shallow MLP vs Deep MLP")
print("="*80)

# 1. Data Preparation
# Define transformations for the training and test sets
transform = transforms.Compose([
    transforms.ToTensor(),  # Convert PIL image to PyTorch Tensor
    transforms.Normalize((0.1307,), (0.3081,))  # Normalize the dataset
])

# Download and load the training and test datasets
train_dataset = datasets.MNIST(root='./data', train=True,
                               transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False,
                              transform=transform, download=True)

# Create data loaders
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# 2. Model Construction
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(28*28, 32)  # Input layer to hidden layer
        self.relu = nn.ReLU()
        self.output = nn.Linear(32, 10)     # Hidden layer to output layer
        self.softmax = nn.LogSoftmax(dim=1)  # Use LogSoftmax for numerical stability

    def forward(self, x):
        x = self.flatten(x)
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        x = self.softmax(x)
        return x

class DeepMLP(nn.Module):
    def __init__(self):
        super(DeepMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.hidden1 = nn.Linear(28*28, 28)
        self.relu1 = nn.ReLU()
        self.hidden2 = nn.Linear(28, 16)
        self.relu2 = nn.ReLU()
        self.hidden3 = nn.Linear(16, 14)
        self.relu3 = nn.ReLU()
        self.output = nn.Linear(14, 10)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.flatten(x)
        x = self.hidden1(x)
        x = self.relu1(x)
        x = self.hidden2(x)
        x = self.relu2(x)
        x = self.hidden3(x)
        x = self.relu3(x)
        x = self.output(x)
        x = self.softmax(x)
        return x

shallow_params = sum(p.numel() for p in MLP().parameters())
deep_params = sum(p.numel() for p in DeepMLP().parameters())
print(f"\nShallow MLP parameters: {shallow_params}")
print(f"Deep MLP parameters: {deep_params}")
print(f"Difference: {deep_params - shallow_params} ({100*(deep_params-shallow_params)/shallow_params:.2f}%)\n")

print("Training Shallow MLP...")
model = MLP()
# 3. Model Compilation
criterion = nn.NLLLoss()  # Negative Log Likelihood Loss (used with LogSoftmax)
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 4. Model Training
epochs = 20
train_losses = []

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    correct = 0

    for data, target in train_loader:
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)  # target is not one-hot encoded in PyTorch
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

    train_losses.append(epoch_loss / len(train_loader))
    train_accuracy = 100. * correct / len(train_loader.dataset)

    print(f'Epoch {epoch+1}/{epochs}, Loss: {train_losses[-1]:.4f}, Accuracy: {train_accuracy:.2f}%')

# 5. Model Evaluation
model.eval()
test_loss = 0
correct = 0

with torch.no_grad():
    for data, target in test_loader:
        output = model(data)
        test_loss += criterion(output, target).item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

test_loss /= len(test_loader)
test_accuracy = 100. * correct / len(test_loader.dataset)

print(f'Shallow MLP Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%\n')

print("Training Deep MLP...")
deep_model = DeepMLP()
deep_criterion = nn.NLLLoss()
deep_optimizer = optim.SGD(deep_model.parameters(), lr=0.01)

deep_train_losses = []

for epoch in range(epochs):
    deep_model.train()
    epoch_loss = 0
    correct = 0

    for data, target in train_loader:
        deep_optimizer.zero_grad()
        output = deep_model(data)
        loss = deep_criterion(output, target)
        loss.backward()
        deep_optimizer.step()

        epoch_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

    deep_train_losses.append(epoch_loss / len(train_loader))
    train_accuracy = 100. * correct / len(train_loader.dataset)

    print(f'Epoch {epoch+1}/{epochs}, Loss: {deep_train_losses[-1]:.4f}, Accuracy: {train_accuracy:.2f}%')

# Evaluate Deep MLP
deep_model.eval()
deep_test_loss = 0
correct = 0

with torch.no_grad():
    for data, target in test_loader:
        output = deep_model(data)
        deep_test_loss += deep_criterion(output, target).item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

deep_test_loss /= len(test_loader)
deep_test_accuracy = 100. * correct / len(test_loader.dataset)

print(f'Deep MLP Test Loss: {deep_test_loss:.4f}, Test Accuracy: {deep_test_accuracy:.2f}%\n')

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Shallow MLP', marker='o', markersize=4)
plt.plot(deep_train_losses, label='Deep MLP', marker='s', markersize=4)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.title('Training Loss Comparison')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.bar(['Shallow MLP', 'Deep MLP'], [test_accuracy, deep_test_accuracy], color=['skyblue', 'salmon'])
plt.ylabel('Test Accuracy (%)')
plt.title('Test Accuracy Comparison')
plt.ylim([0, 100])
for i, v in enumerate([test_accuracy, deep_test_accuracy]):
    plt.text(i, v + 1, f'{v:.2f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('task1_comparison.png', dpi=300, bbox_inches='tight')
print("Task 1 comparison saved as 'task1_comparison.png'\n")

print("="*80)
print("TASK 2: Hyperparameter Tuning (Using Shallow MLP)")
print("="*80)

full_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset_task2 = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset_split, val_dataset_split = random_split(full_train_dataset, [train_size, val_size])

print(f"\nDataset splits:")
print(f"  Train set: {len(train_dataset_split)} samples")
print(f"  Validation set: {len(val_dataset_split)} samples")
print(f"  Test set: {len(test_dataset_task2)} samples\n")

batch_sizes = [32, 64, 128]
learning_rates = [0.005, 0.01, 0.02]
epochs_task2 = 10

results = {}
train_losses_all = {}
val_losses_all = {}
for bs in batch_sizes:
    for lr in learning_rates:
        print(f"{'='*60}")
        print(f"Training with batch_size={bs}, learning_rate={lr}")
        print(f"{'='*60}")
        
        train_loader_hp = DataLoader(train_dataset_split, batch_size=bs, shuffle=True)
        val_loader_hp = DataLoader(val_dataset_split, batch_size=bs, shuffle=False)
        test_loader_hp = DataLoader(test_dataset_task2, batch_size=bs, shuffle=False)
        
        model_hp = MLP()
        criterion_hp = nn.NLLLoss()
        optimizer_hp = optim.SGD(model_hp.parameters(), lr=lr)
        
        train_losses_hp = []
        val_losses_hp = []
        
        for epoch in range(epochs_task2):
            model_hp.train()
            train_loss = 0
            for batch_idx, (data, target) in enumerate(train_loader_hp):
                optimizer_hp.zero_grad()
                output = model_hp(data)
                loss = criterion_hp(output, target)
                loss.backward()
                optimizer_hp.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader_hp)
            train_losses_hp.append(train_loss)
            
            model_hp.eval()
            val_loss = 0
            correct = 0
            with torch.no_grad():
                for data, target in val_loader_hp:
                    output = model_hp(data)
                    val_loss += criterion_hp(output, target).item()
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()
            
            val_loss /= len(val_loader_hp)
            val_losses_hp.append(val_loss)
            val_accuracy = 100. * correct / len(val_loader_hp.dataset)
            
            print(f'Epoch {epoch+1}/{epochs_task2}: Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%')
        
        model_hp.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader_hp:
                output = model_hp(data)
                test_loss += criterion_hp(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        test_loss /= len(test_loader_hp)
        test_accuracy_hp = 100. * correct / len(test_loader_hp.dataset)
        
        print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy_hp:.2f}%\n')
        
        key = f'bs{bs}_lr{lr}'
        results[key] = {
            'model': model_hp,
            'batch_size': bs,
            'learning_rate': lr,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy_hp,
            'val_accuracy': val_accuracy
        }
        train_losses_all[key] = train_losses_hp
        val_losses_all[key] = val_losses_hp

best_key = max(results.keys(), key=lambda k: results[k]['val_accuracy'])
best_model = results[best_key]['model']
best_bs = results[best_key]['batch_size']
best_lr = results[best_key]['learning_rate']

print(f"{'='*60}")
print(f"BEST MODEL: batch_size={best_bs}, learning_rate={best_lr}")
print(f"Validation Accuracy: {results[best_key]['val_accuracy']:.2f}%")
print(f"Test Accuracy: {results[best_key]['test_accuracy']:.2f}%")
print(f"{'='*60}\n")

fig, axes = plt.subplots(len(batch_sizes), len(learning_rates), figsize=(15, 12))
fig.suptitle('Training and Validation Loss Curves for Different Hyperparameters', fontsize=16)

for i, bs in enumerate(batch_sizes):
    for j, lr in enumerate(learning_rates):
        key = f'bs{bs}_lr{lr}'
        ax = axes[i, j]
        
        ax.plot(train_losses_all[key], label='Train Loss', marker='o', markersize=3)
        ax.plot(val_losses_all[key], label='Val Loss', marker='s', markersize=3)
        ax.set_title(f'BS={bs}, LR={lr}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if key == best_key:
            for spine in ax.spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(3)

plt.tight_layout()
plt.savefig('task2_loss_curves.png', dpi=300, bbox_inches='tight')
print("Loss curves saved as 'task2_loss_curves.png'\n")

print("="*80)
print("SUMMARY OF ALL MODELS")
print("="*80)
print(f"{'Batch Size':<12} {'Learning Rate':<15} {'Val Accuracy':<15} {'Test Accuracy':<15}")
print("-"*80)
for bs in batch_sizes:
    for lr in learning_rates:
        key = f'bs{bs}_lr{lr}'
        val_acc = results[key]['val_accuracy']
        test_acc = results[key]['test_accuracy']
        marker = " <- BEST" if key == best_key else ""
        print(f"{bs:<12} {lr:<15.4f} {val_acc:<15.2f} {test_acc:<15.2f}{marker}")
print("="*80 + "\n")

print("Generating confusion matrix for best model...")
best_test_loader = DataLoader(test_dataset_task2, batch_size=best_bs, shuffle=False)

all_preds = []
all_targets = []

best_model.eval()
with torch.no_grad():
    for data, target in best_test_loader:
        output = best_model(data)
        pred = output.argmax(dim=1)
        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(target.cpu().numpy())

cm = confusion_matrix(all_targets, all_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.title(f'Confusion Matrix - Best Model (BS={best_bs}, LR={best_lr})', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.savefig('task2_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved as 'task2_confusion_matrix.png'\n")

print("Confusion Matrix Interpretation:")
print("-" * 60)
for i in range(10):
    total = np.sum(cm[i, :])
    correct = cm[i, i]
    accuracy = 100.0 * correct / total if total > 0 else 0
    print(f"Digit {i}: {correct}/{total} correct ({accuracy:.2f}%)")
    
    misclassifications = [(j, cm[i, j]) for j in range(10) if j != i and cm[i, j] > 0]
    if misclassifications:
        misclassifications.sort(key=lambda x: x[1], reverse=True)
        top_errors = misclassifications[:3]
        error_str = ", ".join([f"{count}x as {digit}" for digit, count in top_errors])
        print(f"         Most common errors: {error_str}")

print()

print("Finding misclassified examples...")
misclassified_examples = []

best_model.eval()
with torch.no_grad():
    for data, target in best_test_loader:
        output = best_model(data)
        pred = output.argmax(dim=1)
        
        for i in range(len(target)):
            if pred[i] != target[i]:
                misclassified_examples.append({
                    'image': data[i].squeeze(),
                    'true': target[i].item(),
                    'pred': pred[i].item(),
                    'probabilities': torch.exp(output[i])
                })
        
        if len(misclassified_examples) >= 20:
            break

fig, axes = plt.subplots(4, 5, figsize=(15, 12))
fig.suptitle('Examples of Misclassified Digits by Best Model', fontsize=16)

for idx, ax in enumerate(axes.flat):
    if idx < len(misclassified_examples):
        example = misclassified_examples[idx]
        img = example['image'].numpy()
        true_label = example['true']
        pred_label = example['pred']
        probs = example['probabilities'].numpy()
        
        ax.imshow(img, cmap='gray')
        ax.set_title(f'True: {true_label}, Pred: {pred_label}\nConf: {probs[pred_label]:.2f}', 
                    fontsize=10, color='red')
        ax.axis('off')
    else:
        ax.axis('off')

plt.tight_layout()
plt.savefig('task2_misclassified_examples.png', dpi=300, bbox_inches='tight')
print(f"Misclassified examples saved as 'task2_misclassified_examples.png'")

print("\n" + "="*80)
print("ALL TASKS COMPLETE!")
print("="*80)
print("Files generated:")
print("  Task 1:")
print("    - task1_comparison.png")
print("  Task 2:")
print("    - task2_loss_curves.png")
print("    - task2_confusion_matrix.png")
print("    - task2_misclassified_examples.png")
print("="*80)
