import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


TRAIN_DIR = r"C:\Users\Administrator\Desktop\急性淋巴细胞白血病与正常细胞白血病数据集\datasets\train"
VAL_DIR = r"C:\Users\Administrator\Desktop\急性淋巴细胞白血病与正常细胞白血病数据集\datasets\val"

BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-4
NUM_CLASSES = 2
MODEL_SAVE_PATH = "leukemia_final.pth"

# 自动检测设备（单GPU/CPU/多GPU）
if torch.cuda.is_available():
    GPU_IDS = list(range(torch.cuda.device_count()))
    MAIN_DEVICE = torch.device(f"cuda:{GPU_IDS[0]}")
    IS_MULTI_GPU = len(GPU_IDS) >= 2
    print(f"检测到GPU: {GPU_IDS}  多GPU模式: {IS_MULTI_GPU}")
else:
    GPU_IDS = []
    MAIN_DEVICE = torch.device("cpu")
    IS_MULTI_GPU = False
    print("未检测到GPU，使用CPU训练")

#  2. 数据加载
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transforms)
val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=val_transforms)

# 适配不同设备的DataLoader配置
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4 if IS_MULTI_GPU else 0,
    pin_memory=True if torch.cuda.is_available() else False,
    drop_last=True if IS_MULTI_GPU else False
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4 if IS_MULTI_GPU else 0,
    pin_memory=True if torch.cuda.is_available() else False
)

class_names = train_dataset.classes
print(f"类别映射: {train_dataset.class_to_idx}")


#  3. 自适应流水线并行模型
class AdaptivePipelineModel(nn.Module):
    def __init__(self, gpu_ids, main_device):
        super().__init__()
        self.gpu_ids = gpu_ids
        self.main_device = main_device
        self.is_multi_gpu = len(gpu_ids) >= 2

        # 定义4个流水线阶段
        self._build_stages()

    def _build_stages(self):
        """根据设备数量分配阶段"""
        # 阶段1：Conv+BN+ReLU+MaxPool
        stage1 = nn.Sequential(
            resnet18(pretrained=True).conv1,
            resnet18(pretrained=True).bn1,
            resnet18(pretrained=True).relu,
            resnet18(pretrained=True).maxpool
        )

        # 阶段2：Layer1
        stage2 = resnet18(pretrained=True).layer1

        # 阶段3：Layer2
        stage3 = resnet18(pretrained=True).layer2

        # 阶段4：Layer3+Layer4+AvgPool+FC
        stage4 = nn.Sequential(
            resnet18(pretrained=True).layer3,
            resnet18(pretrained=True).layer4,
            resnet18(pretrained=True).avgpool,
            nn.Flatten(),
            nn.Linear(resnet18(pretrained=True).fc.in_features, NUM_CLASSES)
        )

        # 多GPU：分配到不同GPU
        if self.is_multi_gpu:
            self.stage1 = stage1.to(f"cuda:{self.gpu_ids[0]}")
            self.stage2 = stage2.to(f"cuda:{self.gpu_ids[1]}")
            self.stage3 = stage3.to(f"cuda:{self.gpu_ids[2 % len(self.gpu_ids)]}")
            self.stage4 = stage4.to(f"cuda:{self.gpu_ids[3 % len(self.gpu_ids)]}")
        # 单GPU/CPU：所有阶段在主设备
        else:
            self.stage1 = stage1.to(self.main_device)
            self.stage2 = stage2.to(self.main_device)
            self.stage3 = stage3.to(self.main_device)
            self.stage4 = stage4.to(self.main_device)

    def forward(self, x):
        """自适应前向传播"""
        # 多GPU：跨GPU异步传输+流水线计算
        if self.is_multi_gpu:
            # 阶段1 → GPU0
            x = x.to(f"cuda:{self.gpu_ids[0]}", non_blocking=True)
            x = self.stage1(x)

            # 阶段2 → GPU1
            x = x.to(f"cuda:{self.gpu_ids[1]}", non_blocking=True)
            x = self.stage2(x)

            # 阶段3 → 下一个GPU
            next_gpu = self.gpu_ids[2 % len(self.gpu_ids)]
            x = x.to(f"cuda:{next_gpu}", non_blocking=True)
            x = self.stage3(x)

            # 阶段4 → 最后一个GPU
            last_gpu = self.gpu_ids[3 % len(self.gpu_ids)]
            x = x.to(f"cuda:{last_gpu}", non_blocking=True)
            x = self.stage4(x)

        # 单GPU/CPU：
        else:
            x = x.to(self.main_device)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)

        return x


# 初始化自适应模型
model = AdaptivePipelineModel(GPU_IDS, MAIN_DEVICE)

# 4. 优化器与损失函数
# 损失函数放在主设备/最后一个GPU
if IS_MULTI_GPU:
    criterion = nn.CrossEntropyLoss().to(f"cuda:{GPU_IDS[3 % len(GPU_IDS)]}")
else:
    criterion = nn.CrossEntropyLoss().to(MAIN_DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)


# 5. 通用训练/验证函数
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    pbar = tqdm(loader, desc="Training (Adaptive Pipeline)")

    for images, labels in pbar:
        # 标签移到损失函数所在设备
        if IS_MULTI_GPU:
            labels = labels.to(f"cuda:{GPU_IDS[3 % len(GPU_IDS)]}", non_blocking=True)
        else:
            labels = labels.to(MAIN_DEVICE)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 计算指标
        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()
        total_samples += images.size(0)

        pbar.set_postfix({
            "Loss": total_loss / total_samples,
            "Acc": f"{100 * total_correct / total_samples:.2f}%",
            "Mode": "Multi-GPU Pipeline" if IS_MULTI_GPU else "Single Device"
        })

    return total_loss / total_samples, 100 * total_correct / total_samples


def validate(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating (Adaptive Pipeline)")
        for images, labels in pbar:
            if IS_MULTI_GPU:
                labels = labels.to(f"cuda:{GPU_IDS[3 % len(GPU_IDS)]}", non_blocking=True)
            else:
                labels = labels.to(MAIN_DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += images.size(0)

            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                "Loss": total_loss / total_samples,
                "Acc": f"{100 * total_correct / total_samples:.2f}%"
            })

    return total_loss / total_samples, 100 * total_correct / total_samples, np.array(all_preds), np.array(all_labels)


# 6. 主训练循环
train_losses, train_accs, val_losses, val_accs = [], [], [], []
best_val_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion)

    scheduler.step()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    # 保存最优模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'model_state_dict': model.state_dict(),
            'best_acc': best_val_acc,
            'class_names': class_names,
            'is_multi_gpu': IS_MULTI_GPU
        }, MODEL_SAVE_PATH)

    print(f"训练 Loss: {train_loss:.4f}   Acc: {train_acc:.2f}%")
    print(f"验证 Loss: {val_loss:.4f}   Acc: {val_acc:.2f}%")

# 7. 结果可视化
# 加载最优模型
checkpoint = torch.load(MODEL_SAVE_PATH, map_location=MAIN_DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
final_val_loss, final_val_acc, final_preds, final_labels = validate(model, val_loader, criterion)

print("\n最终分类报告：")
print(classification_report(final_labels, final_preds, target_names=class_names))

# 绘制训练曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', marker='o')
plt.plot(val_losses, label='Val Loss', marker='s')
plt.title(f'Loss Curve')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Acc', marker='o', color='green')
plt.plot(val_accs, label='Val Acc', marker='s', color='red')
plt.title(f'Accuracy Curve')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('adaptive_pipeline_curves.png')
plt.show()