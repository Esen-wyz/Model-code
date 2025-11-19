import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
from torch.utils.data import random_split

# --------- 数据预处理类 ---------
class ResizeTransform:
    def __init__(self, max_h, max_w):
        self.max_h = max_h
        self.max_w = max_w
        # 双线性插值用于图像
        self.resize_img = transforms.Resize(
            (self.max_h, self.max_w),
            interpolation=transforms.InterpolationMode.BILINEAR
        )
        # 最近邻插值用于 mask
        self.resize_mask = transforms.Resize(
            (self.max_h, self.max_w),
            interpolation=transforms.InterpolationMode.NEAREST
        )

    def __call__(self, image, mask):
        img_resized = self.resize_img(image)
        mask_resized = self.resize_mask(mask)
        return img_resized, mask_resized


# --------- 数据集加载 ---------
class SegDataset(Dataset):
    def __init__(self, images_path, masks_path, transform=None, num_classes=2):
        self.images_path = images_path
        self.masks_path = masks_path
        self.transform = transform
        self.num_classes = num_classes
        self.images_name = sorted(os.listdir(images_path))

        # 计算最大宽高（只做一次）
        max_w, max_h = 0, 0
        for img_name in self.images_name:
            path = os.path.join(self.images_path, img_name)
            with Image.open(path) as img:
                w, h = img.size
                max_w = max(max_w, w)
                max_h = max(max_h, h)
        self.max_w = max_w
        self.max_h = max_h
        print(max_h)
        print(max_w)

    def __len__(self):
        return len(self.images_name)

    def __getitem__(self, idx):
        image_path = os.path.join(self.images_path, self.images_name[idx])
        mask_path = os.path.join(self.masks_path, self.images_name[idx])

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        if self.transform:
            # 使用 transform 对图像和 mask 同步 resize
            image, mask = self.transform(image, mask)

        # 转为 tensor
        image = transforms.ToTensor()(image)
        mask = np.array(mask)
        mask[mask >= self.num_classes] = 255   # ignore_index
        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask



# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor()
# ])

# 如果要用，地址记得改一下
resize_transform = ResizeTransform(max_h=224, max_w=224)

full_dataset = SegDataset(
    images_path=r'D:\vscode-try\FCN-pytorch\FCN-pytorch-master\last',
    masks_path=r'D:\vscode-try\FCN-pytorch\FCN-pytorch-master\last_msk',
    transform=resize_transform,
    num_classes=2
)

data_size = len(full_dataset)
train_size = int(data_size*0.7)  #random_split接受整数
test_size = int(data_size - train_size)
train_dataset,test_dataset= random_split(full_dataset,[train_size,test_size])
train_loader = DataLoader(dataset=train_dataset, batch_size=4, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=4, shuffle=False)



# --------- BasicBlock 和 Bottleneck ---------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.conv3 = nn.Conv2d(out_channel, out_channel * self.expansion, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channel * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += identity
        out = self.relu(out)
        return out


# --------- ResNet 主体 ---------
class ResNet(nn.Module):
    def __init__(self, block, layers):
        super(ResNet, self).__init__()
        self.in_channel = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion)
            )
        layers = [block(self.in_channel, channel, stride=stride, downsample=downsample)]
        self.in_channel = channel * block.expansion
        for _ in range(1, block_num):
            layers.append(block(self.in_channel, channel))
        return nn.Sequential(*layers)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.bn1(x1)
        x1 = self.relu(x1)
        x2 = self.maxpool(x1)

        x3 = self.layer1(x2)
        x4 = self.layer2(x3)
        x5 = self.layer3(x4)
        x6 = self.layer4(x5)

        # 返回每个阶段的特征图，用于解码器跳跃连接
        return x1, x3, x4, x5, x6


# --------- 分割网络：ResNet + U-Net 风格解码器 ---------
class ResNetUNet(nn.Module):
    def __init__(self, block, layers, num_classes=3):
        super(ResNetUNet, self).__init__()
        self.encoder = ResNet(block, layers)

        # 上采样模块
        self.up6 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv6 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.up7 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv7 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.up8 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv8 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.up9 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.conv9 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 最后一层卷积输出
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器
        x1, x3, x4, x5, x6 = self.encoder(x)

        # 解码器 + 跳跃连接
        d6 = self.up6(x6)
        d6 = torch.cat([d6, x5], dim=1)
        d6 = self.conv6(d6)

        d7 = self.up7(d6)
        d7 = torch.cat([d7, x4], dim=1)
        d7 = self.conv7(d7)

        d8 = self.up8(d7)
        d8 = torch.cat([d8, x3], dim=1)
        d8 = self.conv8(d8)

        d9 = self.up9(d8)
        d9 = torch.cat([d9, x1], dim=1)
        d9 = self.conv9(d9)

        out = self.final_conv(d9)
        out = nn.functional.interpolate(out, size=(224,224), mode='bilinear', align_corners=False)

        return out


# --------- 损失函数和优化器 ---------
model = ResNetUNet(BasicBlock, [3, 4, 6, 3], num_classes=3)
criterion = nn.CrossEntropyLoss(ignore_index=255)  # 对于分类任务
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# --------- 训练循环 ---------
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for inputs, targets in train_loader:
        optimizer.zero_grad()

        # 预测
        outputs = model(inputs)

        # 计算损失
        loss = criterion(outputs, targets)
        loss.backward()

        # 更新优化器
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader)}")


# --------- 测试循环 ---------
def evaluate(model, dataloader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            mask = (targets != 255)
            correct += (predicted[mask] == targets[mask]).sum().item()
            total += mask.sum().item()


    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")
    

# 测试阶段
evaluate(model, test_loader)
