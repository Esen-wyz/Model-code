import torch
import torch.nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms
from torch.utils.data import random_split
import numpy as np
import math

# 准备一下可能要的数据
batch_size = 64
image_size = 32
patch_size = 2
embed_dim = 64
input_channel = 3


# 直接用datasets里的数据，32*32*3
transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    )
])

# 要用的话改一下root
full_set = datasets.CIFAR10(
    root='D:/vscode-try',
    train=True,
    download=True,
    transform=transforms
)

#做一下数据切片处理，使测试数据没有被训练过
full_size = len(full_set)
train_size = int(full_size*0.7)
test_size = int(full_size-train_size)
train_set,test_set = random_split(full_set,[train_size,test_size])

train_Loader = DataLoader(dataset=train_set,shuffle=True,batch_size=batch_size)
test_Loader = DataLoader(dataset=test_set,shuffle=False,batch_size=batch_size)


class PatchEmbedding(torch.nn.Module):
    def __init__(self,image_size = image_size,patch_size = 2,embed_dim = 196,input_channel = input_channel):
        super(PatchEmbedding,self).__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patch = (image_size//patch_size)**2 #256个

        self.prof = torch.nn.Conv2d(input_channel,
                                    embed_dim,
                                    kernel_size=patch_size,
                                    stride=patch_size)
        
    def forward(self,x):
        x = self.prof(x)
        x = x.flatten(2)   #B,C,N
        x = x.transpose(1,2)   #B,N,C
        # B是batch_size,C是维度也就是embed_dim,设置成12是因为2*2*3的像素块被打成1*1了，N就是有这么多token流
        return x 
    

class Multihead_Attention(torch.nn.Module):
    def __init__(self,embed_dim,num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_head = num_heads    
        self.head_dim = int(embed_dim/num_heads)     #head_dim是每个头所处理的维度，假设embed_dim=8,num_head=4,那么就只用处理两个

        self.QKV = torch.nn.Linear(embed_dim,embed_dim*3)
        self.over = torch.nn.Linear(embed_dim,embed_dim)

    def forward(self,x):
        B,N,C = x.shape
        QKV = self.QKV(x)
        QKV = QKV.reshape(B,N,3,self.num_head,self.head_dim)  
        QKV = QKV.permute(2,0,3,1,4)   #[3,B,self.num_head,N,self.head_dim]

        Q,K,V = QKV[0],QKV[1],QKV[2]
        # qkv都分到了一个[B,self.num_head,N,self.head_dim]的向量

        attn = (Q@K.permute(0,1,3,2))/(self.head_dim**0.5)   
        # @是矩阵乘法，然后这一步是[B,self.num_head,N,self.head_dim]*[B,self.num_head,self.head_dim,N]得到[B,self.num_head,N,N]
        attn = attn.softmax(dim=-1)
        out = attn@V  # [B,self.num_head,N,self.head_dim]
        out = out.permute(0,2,1,3).reshape(B,N,C)
        out = self.over(out)

        return out


class TransformerEncorder(torch.nn.Module): 
    def __init__(self,embed_dim,num_heads,mlp_redio=4):
        super().__init__()
        self.LN1 = torch.nn.LayerNorm(embed_dim)
        self.LN2 = torch.nn.LayerNorm(embed_dim)

        self.attn = Multihead_Attention(embed_dim,num_heads)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(embed_dim,int(embed_dim*mlp_redio)),
            torch.nn.GELU(),    #高斯线性误差单元，使曲线更平滑
            torch.nn.Linear(int(embed_dim*4),embed_dim)
        )

    def forward(self,x):
        x = x + self.attn(self.LN1(x))
        x = x + self.mlp(self.LN2(x))

        return x


class Vit(torch.nn.Module):
    def __init__(self,num_classes=10,embed_dim=196,num_heads=4,image_size=32,patch_size=2,depth=6):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size,patch_size,embed_dim,input_channel)
        num_patch = self.patch_embed.num_patch

        self.cls_token = torch.nn.Parameter(torch.zeros(1,1,embed_dim))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1,num_patch+1,embed_dim))

        self.transformerblock = torch.nn.Sequential(
            *[TransformerEncorder(embed_dim,num_heads,mlp_redio=4.0) for _ in range(depth)]
        )
        # 这个该死的编码器的层数

        self.LN = torch.nn.LayerNorm(embed_dim)
        self.MLP = torch.nn.Linear(embed_dim,num_classes)

    def forward(self,x):
        B = x.size(0)
        x = self.patch_embed(x)
        # 扔到分块类中

        cls_token = self.cls_token.expand(B,-1,-1)
        x = torch.cat((cls_token,x),dim=1)

        x = x + self.pos_embed
        # 位置编码一下

        x = self.transformerblock(x)
        #扔到编码器中

        x = self.LN(x)

        cls_out = x[:,0]
        # 输出1~10的概率
        return self.MLP(cls_out) 
    

class AdaptiveThreeLR:
    """
    管理 [lr_high, lr_mid, lr_low] 三个学习率，并根据验证集分数自适应更新。
    """

    def __init__(self, lr_high, lr_mid, lr_low, k=5.0, mode='max'):
        """
        :param lr_high: 最大 lr (lr1)
        :param lr_mid:  中间 lr (lr2)
        :param lr_low:  最小 lr (lr3)
        :param k:      自适应步长的超参，越大移动越慢
        :param mode:   'max' 表示分数越大越好 (比如 acc)；'min' 表示越小越好 (比如 loss)
        """
        assert lr_high > lr_mid > lr_low > 0.0, "需要 lr_high > lr_mid > lr_low > 0"
        assert mode in ('max', 'min')

        self.lrs = [float(lr_high), float(lr_mid), float(lr_low)]
        self.k = float(k)
        self.mode = mode
        self.best_idx = 1  # 当前最好的是哪一个 lr

    def _geom_mean(self, a, b):
        """几何平均，用来收缩两边区间"""
        return math.sqrt(a * b)

    def _adaptive_move(self, x_old, x_new):
        """
        在 log 空间里做：x_next = x_old + α (x_new - x_old)
        α = k / (k + d), d = |x_new - x_old|
        """
        d = abs(x_new - x_old)
        alpha = self.k / (self.k + d)
        return x_old + alpha * (x_new - x_old)

    def set_optimizer_lr(self, optimizer: torch.optim.Optimizer, idx: int):
        """把第 idx 个 lr 设置进 optimizer.param_groups"""
        lr = self.lrs[idx]
        for pg in optimizer.param_groups:
            pg['lr'] = lr

    def get_lrs(self):
        return tuple(self.lrs)

    def update_lrs(self, scores):
        """
        根据三个分数更新 self.lrs
        :param scores: [score_lr1, score_lr2, score_lr3]
        """
        assert len(scores) == 3

        # 1. 找出表现最好的一项
        if self.mode == 'max':
            best_idx = max(range(3), key=lambda i: scores[i])
        else:
            best_idx = min(range(3), key=lambda i: scores[i])

        lr1, lr2, lr3 = self.lrs

        if best_idx == 1:
            # 中间 lr2 最好：只收缩两边
            lr1_new = self._geom_mean(lr1, lr2)
            lr3_new = self._geom_mean(lr2, lr3)
            lr2_new = lr2
        elif best_idx == 0:
            # 最大 lr1 最好：lr2 朝 lr1 靠一点
            x_old = math.log(lr2)
            x_new = math.log(lr1)
            x_next = self._adaptive_move(x_old, x_new)
            lr2_new = math.exp(x_next)
            lr1_new = lr1
            lr3_new = self._geom_mean(lr2_new, lr3)
        else:  # best_idx == 2
            # 最小 lr3 最好：lr2 朝 lr3 靠一点
            x_old = math.log(lr2)
            x_new = math.log(lr3)
            x_next = self._adaptive_move(x_old, x_new)
            lr2_new = math.exp(x_next)
            lr3_new = lr3
            lr1_new = self._geom_mean(lr1, lr2_new)

        # 简单保证 lr1_new > lr2_new > lr3_new
        eps = 1e-12
        lr1_new = float(lr1_new)
        lr2_new = float(min(max(lr2_new, lr3_new * (1 + eps)), lr1_new / (1 + eps)))
        lr3_new = float(min(lr3_new, lr2_new / (1 + eps)))

        self.lrs = [lr1_new, lr2_new, lr3_new]
        self.best_idx = best_idx

class AdaptiveThreeAdam:
    """
    包一层 Adam，外面看起来还是一个 optimizer：
        optimate.zero_grad()
        optimate.step()
    再额外提供：
        set_lr_index(idx)   # 选用 lr1 / lr2 / lr3
        update_lrs(scores)  # 根据三个分数更新三个 lr
        get_lrs()
    """

    def __init__(self, params, lr_high, lr_mid, lr_low, k=5.0, mode='max', **adam_kwargs):
        # 先用中间 lr 构造一个真正的 Adam
        self.inner_opt = torch.optim.Adam(params, lr=lr_mid, **adam_kwargs)
        self.controller = AdaptiveThreeLR(lr_high, lr_mid, lr_low, k=k, mode=mode)
        self.current_idx = 1  # 当前使用的是哪个 lr（0/1/2）

        # 把初始 lr 写进 inner_opt
        self.controller.set_optimizer_lr(self.inner_opt, self.current_idx)

    # --------- 对外暴露给训练循环用的接口 ---------

    def zero_grad(self):
        self.inner_opt.zero_grad()

    def step(self):
        self.inner_opt.step()

    def set_lr_index(self, idx: int):
        """在一轮 5 epoch 里，先选好要用的 lr index"""
        self.current_idx = idx
        self.controller.set_optimizer_lr(self.inner_opt, idx)

    def update_lrs(self, scores):
        """每轮测试完 3 个 lr 之后，用 scores 更新三个 lr"""
        self.controller.update_lrs(scores)
        # 更新后，把当前 index 对应的 lr 写回 optimizer
        self.controller.set_optimizer_lr(self.inner_opt, self.current_idx)

    def get_lrs(self):
        return self.controller.get_lrs()

    # 为了兼容保存/加载
    def state_dict(self):
        return {
            "optimizer": self.inner_opt.state_dict(),
            "lrs": self.controller.lrs,
            "current_idx": self.current_idx,
        }

    def load_state_dict(self, state):
        self.inner_opt.load_state_dict(state["optimizer"])
        self.controller.lrs = list(state["lrs"])
        self.current_idx = state["current_idx"]
        self.controller.set_optimizer_lr(self.inner_opt, self.current_idx)


device = "cuda" if torch.cuda.is_available() else "cpu"
model = Vit().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimate = AdaptiveThreeAdam(
    model.parameters(),
    lr_high=1e-4,   # lr1
    lr_mid=1e-7,    # lr2
    lr_low=1e-10,    # lr3
    k=5.0,          # 控制“挪动速度”的超参数
    mode='max'      # 我们用 acc 当评分（越大越好）
)


def train(model,loader):
    model.train()
    correct,total,loss_sum = 0,0,0

    for imgs,labels in loader:
        imgs,labels = imgs.to(device),labels.to(device)

        pred = model(imgs)
        loss = criterion(pred,labels)

        optimate.zero_grad()
        loss.backward()
        optimate.step()

        loss_sum += loss.item()
        _,predict = pred.max(1)
        total += labels.size(0)
        correct += predict.eq(labels).sum().item()

    loss_avg = loss_sum/len(loader)
    acc = correct/total
    return loss_avg,acc
    

def test(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            pred = model(imgs)
            loss = criterion(pred, labels)

            loss_sum += loss.item()
            _, predict = pred.max(1)
            total += labels.size(0)                         # 累计样本数
            correct += predict.eq(labels).sum().item()      # 累计预测对的个数

    loss_avg = loss_sum / len(loader)
    acc = correct / total                                  # 注意是除以 total，而不是别的
    return loss_avg, acc


"""   
for i in range(10):
    loss_avg,acc = train(model,train_Loader)
    print("loss_avg=",loss_avg,"acc=",acc)

finally_acc = test(model,test_Loader)
print("finally_acc=",finally_acc)

"""


segment_epochs = 5   # 每个学习率连续训练多少个 epoch
num_rounds = 5       # 总共做多少轮（三个 lr 一轮）

for r in range(num_rounds):
    print(f"\n===== Round {r} 开始 =====")
    scores = [0.0, 0.0, 0.0]   # 存每个 lr 对应的验证指标（这里用 val_acc）

    # 依次测试 lr1, lr2, lr3
    for lr_idx in range(3):
        # 选用第 lr_idx 个学习率
        optimate.set_lr_index(lr_idx)
        current_lrs = optimate.get_lrs()
        print(f"\n[Round {r}] 使用 lr_idx={lr_idx}, lr={current_lrs[lr_idx]:.6e}")

        # 用这个 lr 连续训练 segment_epochs 个 epoch
        for e in range(segment_epochs):
            train_loss, train_acc = train(model, train_Loader)
            print(f"  epoch {e+1}/{segment_epochs} | "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")

        # 这一段训练完后，在验证集/测试集上评估一次
        val_loss, val_acc = test(model, test_Loader)
        scores[lr_idx] = val_acc   # 因为我们在 AdaptiveThreeAdam 里用 mode='max'
        print(f"  -> 验证: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

    # 三个 lr 都测完，用 scores 更新三个学习率
    optimate.update_lrs(scores)
    print(f"Round {r} 结束，更新后的三个 lr: {optimate.get_lrs()}")


final_loss, final_acc = test(model, test_Loader)
print(f"\n最终测试: loss={final_loss:.4f}, acc={final_acc:.4f}")


