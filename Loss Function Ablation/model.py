import torch.nn as nn
import torch
import torch.nn.functional as F


class Classifier_1fc(nn.Module):
    def __init__(self, n_channels, n_classes, droprate=0.0):
        super(Classifier_1fc, self).__init__()
        self.fc = nn.Linear(n_channels, n_classes)
        self.droprate = droprate
        if self.droprate != 0.0:
            self.dropout = torch.nn.Dropout(p=self.droprate)

    def forward(self, x):

        if self.droprate != 0.0:
            x = self.dropout(x)
        x = self.fc(x)
        return x
    
class Attention_Gated(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(Attention_Gated, self).__init__()

        self.L = L
        self.D = D
        self.K = K

        self.attention_V = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh()
        )

        self.attention_U = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Sigmoid()
        )
        self.attention_weights = nn.Linear(self.D, self.K)

    def forward(self, x):
        ## x: N x L
        A_V = self.attention_V(x)  # NxD
        A_U = self.attention_U(x)  # NxD
        A = self.attention_weights(A_V * A_U) # NxK
        A = torch.transpose(A, 1, 0)  # KxN


        return A  ### K x N

class DimReduction(nn.Module):
    def __init__(self, n_channels, m_dim=512, numLayer_Res=0):
        super(DimReduction, self).__init__()
        self.fc1 = nn.Linear(n_channels, m_dim, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.numRes = numLayer_Res

        self.resBlocks = []
        for ii in range(numLayer_Res):
            self.resBlocks.append(residual_block(m_dim))
        self.resBlocks = nn.Sequential(*self.resBlocks)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu1(x)

        if self.numRes > 0:
            x = self.resBlocks(x)

        return x

class residual_block(nn.Module):
    def __init__(self, nChn=512):
        super(residual_block, self).__init__()
        self.block = nn.Sequential(
                nn.Linear(nChn, nChn, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(nChn, nChn, bias=False),
                nn.ReLU(inplace=True),
            )
    def forward(self, x):
        tt = self.block(x)
        x = x + tt
        return x


class ABMIL(nn.Module):
    def __init__(self, conf, D=128, droprate=0):
        super(ABMIL, self).__init__()
        self.dimreduction = DimReduction(conf.D_feat, conf.D_inner)
        self.attention = Attention_Gated(conf.D_inner, D, 1)
        self.classifier = Classifier_1fc(conf.D_inner, conf.n_class, droprate)

    def forward(self, x): ## x: N x L
        x = x[0]
        med_feat = self.dimreduction(x)
        A = self.attention(med_feat)  ## K x N

        A_out = A
        A = F.softmax(A, dim=1)  # softmax over N
        afeat = torch.mm(A, med_feat) ## K x L
        outputs = self.classifier(afeat)
        return outputs
    
#################################################################################

class MultiHeadGatedAttention(nn.Module):
    def __init__(self, L=512, D=128, num_heads=4):
        super().__init__()
        # super(MultiHeadGatedAttention).__init__()
        self.L = L
        self.D = D
        self.num_heads = num_heads

        self.attention_V = nn.Linear(L, D * num_heads)
        self.attention_U = nn.Linear(L, D * num_heads)
        self.attention_w = nn.Linear(D, 1)

    def forward(self, x):
        N = x.size(0)  # num instances

        V = torch.tanh(self.attention_V(x))    # (N, D*heads)
        U = torch.sigmoid(self.attention_U(x)) # (N, D*heads)

        # reshape -> (N, heads, D)
        V = V.view(N, self.num_heads, self.D)
        U = U.view(N, self.num_heads, self.D)

        # gated: (N, heads, D)
        gated = V * U
        gated = gated.transpose(0, 1)  # (heads, N, D)

        # attention_w applied head-wise: input (heads, N, D) -> (heads, N, 1)
        A = self.attention_w(gated)  # (heads, N, 1)
        A = A.squeeze(-1)            # (heads, N)

        # softmax over instances for each head
        A = F.softmax(A, dim=1)     # (heads, N)

        return A   # (heads, N)

class ABMIL_Multihead(nn.Module):
    def __init__(self, conf, D=128, droprate=0, num_heads=4):
        super(ABMIL_Multihead, self).__init__()

        self.num_heads = num_heads
        self.dimreduction = DimReduction(conf.D_feat, conf.D_inner)

        self.attention = MultiHeadGatedAttention(
            L=conf.D_inner,
            D=D,
            num_heads=num_heads
        )

        self.classifier = Classifier_1fc(
            conf.D_inner * num_heads,
            conf.n_class,
            droprate
        )

    def forward(self, x, return_attn = False):
        x = x[0]                   # (N, D_feat)
        med_feat = self.dimreduction(x)   # (N, D_inner)

        A = self.attention(med_feat)      # (heads, N)

        afeat = torch.matmul(A, med_feat) # (heads, D_inner)

        # flatten
        afeat_flat = afeat.view(1, -1)       # (heads * D_inner)

        outputs = self.classifier(afeat_flat)

        if return_attn:
            return outputs, A
        return outputs

from sparsemax import Sparsemax
from entmax import entmax15

class EntmaxAttentionMIL(nn.Module):
    def __init__(self, conf, D):
        super().__init__()
        self.dimreduction = DimReduction(conf.D_feat, conf.D_inner)

        self.att_V = nn.Linear(conf.D_inner, conf.D_inner)
        self.att_U = nn.Linear(conf.D_inner, conf.D_inner)
        self.att_w = nn.Linear(conf.D_inner, 1)

        self.classifier = Classifier_1fc(conf.D_inner, conf.n_class)

    def forward(self, x):
        x = x[0]
        feat = self.dimreduction(x)

        V = torch.tanh(self.att_V(feat))
        U = torch.sigmoid(self.att_U(feat))

        raw_A = self.att_w(V * U)
        A = entmax15(raw_A, dim=0)

        bag_feat = torch.sum(A * feat, dim=0)
        logits = self.classifier(bag_feat.unsqueeze(0))
        return logits