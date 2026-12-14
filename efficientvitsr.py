import numpy as np
import torch
import torch.nn as nn
import os
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data import random_split
from torchvision.transforms import ToTensor
import random
from sklearn.model_selection import KFold
from torch.utils.data import Subset
from torch.utils.data import DataLoader
from pytorch_msssim import ssim



HR_ROOT = r"C:\Users\dhami\Documents\Div2K\DIV2K_train_HR_patches"

LR_ROOT = r"C:\Users\dhami\Documents\Div2K\DIV2K_train_LR_x2_camera_and_falling_rain\DIV2K_train_LR_x2_camera_and_falling_rain"

class DIV2KDataset(Dataset):
    def __init__(self, hr_root, lr_root):
        self.hr_root = hr_root
        self.lr_root = lr_root

        self.image_folders = []

        self.transform = ToTensor()

        for folder in sorted(os.listdir(hr_root)):
            hr_folder = os.path.join(
                hr_root,
                folder
            )

            lr_folder = os.path.join(
                lr_root,
                folder
            )

            if not os.path.isdir(hr_folder):
                continue

            if not os.path.isdir(lr_folder):
                continue

            valid = True

            for patch_number in range(1, 5):

                filename = f"patch_{patch_number}.png"

                hr_path = os.path.join(
                    hr_folder,
                    filename
                )

                lr_path = os.path.join(
                    lr_folder,
                    filename
                )

                if not os.path.exists(hr_path):

                    print(
                        "Missing HR:",
                        hr_path
                    )
                    valid = False

                if not os.path.exists(lr_path):

                    print(
                        "Missing LR:",
                        lr_path
                    )

                    valid = False
            if valid:
                self.image_folders.append(folder)

        print(
            "Valid matched image folders:",
            len(self.image_folders)
        )

    def __len__(self):
        return len(self.image_folders)

    def __getitem__(self, idx):

        folder = self.image_folders[idx]

        hr_folder = os.path.join(
            self.hr_root,
            folder
        )

        lr_folder = os.path.join(
            self.lr_root,
            folder
        )

        hr_patches = []

        lr_patches = []

        for patch_number in range(1, 5):
            
            
            filename = f"patch_{patch_number}.png"
            hr_path = os.path.join(
                hr_folder,
                filename
            )

            lr_path = os.path.join(
                lr_folder,
                filename
            )

            hr = Image.open(
                hr_path
            ).convert("RGB")

            lr = Image.open(
                lr_path
            ).convert("RGB")

            hr = self.transform(hr)
            lr = self.transform(lr)

            hr_patches.append(hr)
            lr_patches.append(lr)

        lr_patches = torch.stack(
            lr_patches
        )

        hr_patches = torch.stack(
            hr_patches
        )

        return lr_patches, hr_patches



dataset = DIV2KDataset(
    HR_ROOT,
    LR_ROOT
)


print(
    "Dataset length:",
    len(dataset)
)

lr, hr = dataset[0]        

print(
    "LR shape:",
    lr.shape
)

print(
    "HR shape:",
    hr.shape
)

print(
    "LR min:",
    lr.min().item()
)

print(
    "LR max:",
    lr.max().item()
)

print(
    "HR min:",
    hr.min().item()
)

print(
    "HR max:",
    hr.max().item()
)

total_images = len(dataset)

all_indices = list(
    range(total_images)
)

random.seed(42)

random.shuffle(
    all_indices
)

all_indices = all_indices[:800]


print(
    "Images used for experiment:",
    len(all_indices)
)

num_folds = 10

validation_size = 100

folds = []

for fold in range(num_folds):
    rng = random.Random(
        42 + fold
    )
    val_indices = rng.sample(
        all_indices,
        validation_size
    )
    val_set = set(
        val_indices
    )
    train_indices = [

        idx

        for idx in all_indices

        if idx not in val_set

    ]
    assert len(train_indices) == 700
    assert len(val_indices) == 100
    folds.append(
        (
            train_indices,
            val_indices
        )
    )




class AttentionHead(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        head_dim=32
        ):
        super().__init__()
        self.embed_dim=embed_dim
        self.head_dim=head_dim

        self.WQ=nn.Linear(embed_dim,head_dim)
        self.WK=nn.Linear(embed_dim,head_dim)
        self.WV=nn.Linear(embed_dim,head_dim)

        self.dwconv3=nn.Conv2d(
            head_dim,
            head_dim,
            kernel_size=3,
            padding=1,
            groups=head_dim
            )

        self.gconv3=nn.Conv2d(
            head_dim,
            head_dim,
            kernel_size=1,
            groups=4
            )

        self.dwconv5=nn.Conv2d(
            head_dim,
            head_dim,
            kernel_size=5,
            padding=2,
            groups=head_dim
            )

        self.gconv5=nn.Conv2d(
            head_dim,
            head_dim,
            kernel_size=1,
            groups=4
            )

        self.branch_fusion=nn.Linear(
            head_dim*3,
            head_dim
            )

        self.initialize_weights()

        


    def initialize_weights(self):
        

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.trunc_normal_(
                    m.weight,
                    std=0.02
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out"
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    def linear_attention(self, q, k, v, eps=1e-6):
    # q and k have already passed through ReLU.
        output_dtype = v.dtype

        # Accumulate in float32, including during mixed-precision training.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.float()
            k = k.float()
            v = v.float()

            kv = k.transpose(-2, -1) @ v
            numerator = q @ kv

            denominator = (
                q * k.sum(dim=1, keepdim=True)
            ).sum(dim=-1, keepdim=True)

            output = numerator / denominator.clamp_min(eps)

        return output.to(output_dtype)

    def forward(self,x,H,W):
        B,N,C=x.shape

        
        Q=self.WQ(x)
        K=self.WK(x)
        V=self.WV(x)

        Q1=Q.clone()
        K1=K.clone()
        V1=V.clone()

        
        Q1=torch.relu(Q1)
        K1=torch.relu(K1)

        branch1=self.linear_attention(Q1,K1,V1)

        Q2=Q.clone()
        K2=K.clone()
        V2=V.clone()

        Q2=Q2.transpose(1,2)
        K2=K2.transpose(1,2)
        V2=V2.transpose(1,2)

        Q2=Q2.reshape(B,self.head_dim,H,W)
        K2=K2.reshape(B,self.head_dim,H,W)
        V2=V2.reshape(B,self.head_dim,H,W)

        Q2=self.dwconv3(Q2)
        Q2=self.gconv3(Q2)

        K2=self.dwconv3(K2)
        K2=self.gconv3(K2)

        V2=self.dwconv3(V2)
        V2=self.gconv3(V2)

        Q2=Q2.flatten(2)
        K2=K2.flatten(2)
        V2=V2.flatten(2)

        Q2=Q2.transpose(1,2)
        K2=K2.transpose(1,2)
        V2=V2.transpose(1,2)

        Q2=torch.relu(Q2)
        K2=torch.relu(K2)

        branch2=self.linear_attention(Q2,K2,V2)

        Q3=Q.clone()
        K3=K.clone()
        V3=V.clone()

        Q3=Q3.transpose(1,2)
        K3=K3.transpose(1,2)
        V3=V3.transpose(1,2)

        Q3=Q3.reshape(B,self.head_dim,H,W)
        K3=K3.reshape(B,self.head_dim,H,W)
        V3=V3.reshape(B,self.head_dim,H,W)

        Q3=self.dwconv5(Q3)
        Q3=self.gconv5(Q3)

        K3=self.dwconv5(K3)
        K3=self.gconv5(K3)

        V3=self.dwconv5(V3)
        V3=self.gconv5(V3)

        Q3=Q3.flatten(2)
        K3=K3.flatten(2)
        V3=V3.flatten(2)

        Q3=Q3.transpose(1,2)
        K3=K3.transpose(1,2)
        V3=V3.transpose(1,2)

        Q3=torch.relu(Q3)
        K3=torch.relu(K3)

        branch3=self.linear_attention(Q3,K3,V3)

        
        output=torch.cat([branch1,branch2,branch3],dim=-1)

        output=self.branch_fusion(output)

        return output

    

        
        

        

class MultiScaleAttention(nn.Module):
    def __init__(self,embed_dim=128,num_heads=4):
        super().__init__()
        self.embed_dim=embed_dim
        self.num_heads=num_heads
        self.head_dim=embed_dim//num_heads

        self.norm = nn.LayerNorm(embed_dim)

        self.heads=nn.ModuleList(
            [
                AttentionHead(
                    embed_dim,
                    self.head_dim
                    )
                for i in range(num_heads)
                ]
            )

        self.output_projection=nn.Linear(
            embed_dim,
            embed_dim
            )

        nn.init.trunc_normal_(
            self.output_projection.weight,
            std=0.02
        )

        nn.init.zeros_(
            self.output_projection.bias
        )

    def forward(self,x,H,W):
        residual=x

        x=self.norm(x)

        outputs=[]

        for head in self.heads:
            outputs.append(head(x,H,W))

        x=torch.cat(outputs,dim=-1)

        x=self.output_projection(x)

        x=x+residual

        return x

class FFN(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        hidden_dim=512
        ):

        super().__init__()

        self.hidden_dim=hidden_dim

        self.norm=nn.LayerNorm(embed_dim)

        self.fc1=nn.Linear(
            embed_dim,
            hidden_dim
            )

        self.dwconv=nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim
            )

        self.activation=nn.GELU()

        self.fc2=nn.Linear(
            hidden_dim,
            embed_dim
            )

        self.initialize_weights()

    def initialize_weights(self):
        

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.trunc_normal_(
                    m.weight,
                    std=0.02
                )

                if m.bias is not None:

                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out"
                )

                if m.bias is not None:

                    nn.init.zeros_(m.bias)


    def forward(self,x,H,W):
        residual=x

        B,N,C=x.shape

        x=self.norm(x)

        x=self.fc1(x)

        x=x.transpose(1,2)

        x=x.reshape(
            B,
            self.hidden_dim,
            H,
            W
            )

        x=self.dwconv(x)

        x=self.activation(x)

        x=x.flatten(2)

        x=x.transpose(1,2)

        x=self.fc2(x)

        x=x+residual

        return x


class EfficientViTBlock(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        hidden_dim=512
        ):

        super().__init__()

        self.attention=MultiScaleAttention(
            embed_dim=embed_dim,
            num_heads=num_heads
            )

        self.ffn=FFN(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim
            )

    def forward(self,x,H,W):
        x=self.attention(x,H,W)
        x=self.ffn(x,H,W)

        return x

class MSSRA(nn.Module):
    def __init__(self,channels):
        super().__init__()

        self.branch1=nn.Conv2d(
            channels,
            channels//4,
            kernel_size=1
            )
        self.branch2=nn.Conv2d(
            channels,
            channels//4,
            kernel_size=3,
            padding=1
            )
        self.branch3=nn.Conv2d(
            channels,
            channels//4,
            kernel_size=5,
            padding=2
            )

        self.fusion=nn.Sequential(
            nn.Conv2d(
                3*(channels//4),
                channels,
                kernel_size=1
                ),
            nn.GELU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
                ),
            nn.Sigmoid()
            )
    def forward(self,x):
        b1=self.branch1(x)
        b2=self.branch2(x)
        b3=self.branch3(x)

        multi_scale=torch.cat([b1,b2,b3],dim=1)
        attention=self.fusion(multi_scale)

        out=x*attention

        return out
    
        


class ResidualEfficientViTBlock(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        hidden_dim=512
        ):

        super().__init__()

        self.embed_dim=embed_dim
        self.num_heads=num_heads
        self.hidden_dim=hidden_dim

        self.blocks=nn.ModuleList(
            [
                EfficientViTBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim
                    )
                for _ in range(4)
                ]
            )

        self.conv1=nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
            )
        self.conv2=nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
            )
        self.mssra=MSSRA(embed_dim)

    def forward(self,x,H,W):
        B,N,C=x.shape
        residual=x

        for block in self.blocks:
            x=block(x,H,W)

        x=x.transpose(1,2)

        x=x.reshape(
            B,
            self.embed_dim,
            H,
            W
            )
        x=self.conv1(x)
        x=self.conv2(x)

        x=self.mssra(x)

        x=x.flatten(2)
        x=x.transpose(1,2)

        x+=residual

        return x


    

    
            

class EfficientViTSR(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        hidden_dim=512,
        
        scale=2
        ):

        super().__init__()

        self.embed_dim=embed_dim
        self.scale=scale

        
        

        self.shallow_features=nn.Sequential(
            nn.Conv2d(
                3,
                embed_dim,
                kernel_size=3,
                padding=1
                )
            )

        

        self.blocks=nn.ModuleList(
            [
                ResidualEfficientViTBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim
                    )
                for _ in range(3)
                ]
            )

        self.reconstruction1=nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
            )
        self.reconstruction2=nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
            )
        self.reconstruction3=nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
            )

        self.upsample=nn.Conv2d(
            embed_dim,
            64*scale*scale,
            kernel_size=3,
            padding=1
            )

        self.pixel_shuffle=nn.PixelShuffle(scale)

        self.rgb=nn.Conv2d(
            64,
            3,
            kernel_size=3,
            padding=1
            )

        self.block_fusion=nn.Conv2d(
            len(self.blocks)*embed_dim,
            embed_dim,
            kernel_size=1
            )

        

        


    def forward(self,x):
        B,C,H,W=x.shape

        

        x=self.shallow_features(x)
        shallow=x

        x=x.flatten(2)

        x=x.transpose(1,2)

        block_outputs=[]

        for block in self.blocks:
            
            
            x=block(x,H,W)
            block_outputs.append(x)


        
            

        


        feature_maps=[]
        for feature in block_outputs:
            feature=feature.transpose(1,2)
            feature=feature.reshape(
                B,
                self.embed_dim,
                H,
                W
                )
            feature_maps.append(feature)

        x=torch.cat(feature_maps,dim=1)

        x=self.block_fusion(x)
        residual=x

        x=self.reconstruction1(x)
        x=self.reconstruction2(x)
        x=self.reconstruction3(x)

        x+=residual

        x=x+shallow

        x=self.upsample(x)

        x=self.pixel_shuffle(x)

        x=self.rgb(x)

        

        

        return x


def calculate_psnr(prediction, target):

    mse = torch.mean((prediction - target) ** 2)

    if mse == 0:

        return 100

    psnr = 10 * torch.log10(1.0 / mse)

    return psnr.item()



def calculate_ssim(prediction, target):

    score = ssim(

        prediction,

        target,

        data_range=1.0,

        size_average=True

    )

    return score.item()
    

criterion=nn.L1Loss()




device = torch.device(

    "cuda" if torch.cuda.is_available()

    else "cpu"

)

num_epochs = 715



for fold, (train_indices, val_indices) in enumerate(

    folds

):

    print(f"\n========== Fold {fold+1} ==========")


    print(
        "Training images:",
        len(train_indices)
    )

    print(
        "Validation images:",
        len(val_indices)
    )
    train_subset = Subset(

        dataset,

        train_indices
    )

    val_subset = Subset(

        dataset,

        val_indices
    )

    

    train_loader = DataLoader(

        train_subset,

        batch_size=1,

        shuffle=True,

        num_workers=0,

        pin_memory=True
    )

    val_loader = DataLoader(

        val_subset,

        batch_size=1,

        shuffle=False,

        num_workers=0,

        pin_memory=True
    )

    



    model=EfficientViTSR(
        embed_dim=128,
        num_heads=4,
        hidden_dim=512,
        
        scale=2
        ).to(device)

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=2e-4,

        betas=(0.9,0.99),

        weight_decay=1e-5

    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(

    optimizer,

    milestones=[25000, 400000, 450000, 475000],

    gamma=0.5
)


    best_val_loss = float("inf")

    for epoch in range(num_epochs):
         print('Epoch started')
         model.train()
         train_loss=0
         i=0

         for lr,hr in train_loader:
             lr=lr.squeeze(0)
             hr=hr.squeeze(0)
             
             lr=lr.to(device,non_blocking=True)
             hr=hr.to(device,non_blocking=True)

             prediction=model(lr)

             loss=criterion(
                 prediction,
                 hr
                 )

             optimizer.zero_grad()

             loss.backward()

             optimizer.step()

             scheduler.step()

             train_loss+=loss.item()

             print('Batch done',i)
             i+=1

         train_loss/=len(train_loader)

         model.eval()

         val_loss=0

         total_psnr=0

         total_ssim=0

         with torch.no_grad():
             
             
             for lr,hr in val_loader:
                 lr=lr.squeeze(0)
                 hr=hr.squeeze(0)
                 
                 lr=lr.to(device,non_blocking=True)
                 hr=hr.to(device,non_blocking=True)

                 prediction=model(lr)

                 print("LR:", lr.shape)
                 print("HR:", hr.shape)
                 print("Prediction:", prediction.shape)

                 print("LR range:",
                 lr.min().item(),
                 lr.max().item())

                 print("HR range:",
                 hr.min().item(),
                 hr.max().item())

                 print("Prediction range:",
                 prediction.min().item(),
                 prediction.max().item())

                 print("PSNR:",
                 calculate_psnr(prediction, hr))

                 print("SSIM:",
                 calculate_ssim(prediction, hr))

                 loss=criterion(
                    prediction,
                    hr
                    )

                 val_loss+=loss.item()
                 total_psnr+=calculate_psnr(
                    prediction,
                    hr
                    )
                 total_ssim+=calculate_ssim(
                    prediction,
                    hr
                    )
         val_loss/=len(val_loader)
         avg_psnr=total_psnr/len(val_loader)
         avg_ssim=total_ssim/len(val_loader)

         print(

            f"Fold {fold+1} | "

            f"Epoch {epoch+1}/{num_epochs} | "

            f"Train: {train_loss:.4f} | "

            f"Val: {val_loss:.4f} | "

            f"PSNR: {avg_psnr:.2f} dB | "

            f"SSIM: {avg_ssim:.4f}"

        )

         if val_loss < best_val_loss:
             

             best_val_loss = val_loss

             torch.save(

                model.state_dict(),

                f"best_fold_deraining_{fold+1}.pth"

            )










        


        
