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
