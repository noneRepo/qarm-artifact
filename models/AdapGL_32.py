import math
import torch
import torch.nn.functional as F
import numpy as np

from .ASTGCN import TemporalAttention  # 仅用到 TemporalAttention
from .DCRNN import GeneralDCRNN, DCGRULayer


#########################################################
# 1. GraphConv: 用 GraphSAGE 逻辑代替 cheb_conv/gcn_conv
#########################################################
class GraphConv(torch.nn.Module):
    def __init__(self, f_in, num_cheb_filter, conv_type='sage', **kwargs):
        super(GraphConv, self).__init__()
        self.K = 1
        self.with_self = kwargs.get('with_self', True)

        self.linear_neighbor = torch.nn.Linear(f_in, num_cheb_filter, bias=False)
        if self.with_self:
            self.linear_self = torch.nn.Linear(f_in, num_cheb_filter, bias=False)

        self.activation = kwargs.get('activation', torch.relu)

    def graph_sage_conv(self, x, adj_mx):
        # 确保输入为 torch.float32
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)

        print(f"[GraphConv] Input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"[GraphConv] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        neighbor_h = torch.matmul(adj_mx, x)
        h = self.linear_neighbor(neighbor_h)
        if self.with_self:
            self_h = self.linear_self(x)
            h = h + self_h
        if self.activation:
            h = self.activation(h)

        print(f"[GraphConv] Output h dtype: {h.dtype}, shape: {h.shape}")
        return h

    def forward(self, x, adj_mx):
        return self.graph_sage_conv(x, adj_mx)


#########################################################
# 2. GraphLearn (不变) - 自适应图学习
#########################################################
class GraphLearn(torch.nn.Module):
    def __init__(self, num_nodes, init_feature_num):
        super(GraphLearn, self).__init__()
        self.epsilon = 1 / num_nodes * 0.5
        self.beta = torch.nn.Parameter(
            torch.rand(num_nodes, dtype=torch.float32),
            requires_grad=True
        )
        self.w1 = torch.nn.Parameter(
            torch.zeros((num_nodes, init_feature_num), dtype=torch.float32),
            requires_grad=True
        )
        self.w2 = torch.nn.Parameter(
            torch.zeros((num_nodes, init_feature_num), dtype=torch.float32),
            requires_grad=True
        )
        self.attn = torch.nn.Conv2d(2, 1, kernel_size=1)

        torch.nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))

    def forward(self, adj_mx):
        adj_mx = adj_mx.to(torch.float32)
        print(f"[GraphLearn] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        new_adj_mx = torch.mm(self.w1, self.w2.T) - torch.mm(self.w2, self.w1.T)
        new_adj_mx = torch.relu(new_adj_mx + torch.diag(self.beta))
        attn = torch.sigmoid(self.attn(torch.stack((new_adj_mx, adj_mx), dim=0).unsqueeze(dim=0)).squeeze())
        new_adj_mx = attn * new_adj_mx + (1. - attn) * adj_mx
        d = new_adj_mx.sum(dim=1) ** (-0.5)
        new_adj_mx = torch.relu(d.view(-1, 1) * new_adj_mx * d - self.epsilon)
        d = new_adj_mx.sum(dim=1) ** (-0.5)
        new_adj_mx = d.view(-1, 1) * new_adj_mx * d

        print(f"[GraphLearn] Output new_adj_mx dtype: {new_adj_mx.dtype}, shape: {new_adj_mx.shape}")
        return new_adj_mx


#########################################################
# 3. ChannelAttention
#########################################################
class ChannelAttention(torch.nn.Module):
    def __init__(self, c_in):
        super(ChannelAttention, self).__init__()
        self.r = 0.5
        hidden_size = int(c_in / self.r)
        self.w1 = torch.nn.Linear(c_in, hidden_size, bias=False)
        self.w2 = torch.nn.Linear(hidden_size, c_in, bias=False)

    def forward(self, x):
        y = x.mean(dim=(-1, -2))  # 平均过空间维度
        y = torch.sigmoid(self.w2(torch.relu(self.w1(y))))
        return y.unsqueeze(dim=-1)


#########################################################
# 4. AdapGLBlockT
#########################################################
class AdapGLBlockT(torch.nn.Module):
    def __init__(self, c_in, f_in, rnn_hidden_size, rnn_layer_num, num_cheb_filter,
                 conv_type, batch_first=True, with_res=False, K=3):
        super(AdapGLBlockT, self).__init__()
        self.with_res = with_res
        self.batch_first = batch_first
        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_layer_num = rnn_layer_num

        self.rnn = DCGRULayer(num_cheb_filter, rnn_hidden_size, rnn_layer_num, use_gc=False)
        self.temporal_att = ChannelAttention(c_in)

        self.graph_conv_1 = GraphConv(f_in, num_cheb_filter // 2, conv_type='sage', K=1, activation=None, with_self=False)
        self.graph_conv_2 = GraphConv(f_in, num_cheb_filter // 2, conv_type='sage', K=1, activation=None, with_self=False)

        self.layer_norm = torch.nn.LayerNorm(num_cheb_filter)

    def forward(self, x, adj_mx):
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)
        print(f"[AdapGLBlockT] Input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"[AdapGLBlockT] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        h = self.graph_conv_1(x, adj_mx)
        h = torch.relu(h)
        print(f"[AdapGLBlockT] After GraphConv h dtype: {h.dtype}, shape: {h.shape}")

        h = self.rnn(h)
        print(f"[AdapGLBlockT] After RNN h dtype: {h.dtype}, shape: {h.shape}")

        b, c, n, f = h.size()
        h_tat = self.temporal_att(h)  # shape (b, c, 1)
        h = (h.view(b, c, -1) * h_tat).reshape(b, c, n, f)
        h = self.layer_norm(h)
        if not self.batch_first:
            h = h.transpose(0, 1)

        print(f"[AdapGLBlockT] Output h dtype: {h.dtype}, shape: {h.shape}")
        return h


#########################################################
# 5. AdapGLA
#########################################################
class AdapGLA(torch.nn.Module):
    def __init__(self, **kwargs):
        super(AdapGLA, self).__init__()
        num_block = kwargs.get('num_block', 2)
        num_nodes = kwargs.get('num_nodes', None)
        c_in = kwargs.get('step_num_in', 12)
        c_out = kwargs.get('step_num_out', 12)
        f_in = kwargs.get('input_size', 1)
        kernel_size = kwargs.get('kernel_size', 3)
        num_time_filter = kwargs.get('num_time_filter', 64)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        conv_type = 'sage'

        self.block_list = torch.nn.ModuleList()
        for i in range(num_block):
            tmp_f_in = f_in if i == 0 else num_time_filter
            self.block_list.append(AdapGLBlockT(c_in, tmp_f_in, 64, 1, num_cheb_filter, conv_type=conv_type))

        self.final_conv = torch.nn.Conv2d(c_in, c_out, (1, num_time_filter))

    def forward(self, x, adj_mx):
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)
        print(f"[AdapGLA] Input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"[AdapGLA] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        h = x
        for i, block in enumerate(self.block_list):
            h = block(h, adj_mx)
            print(f"[AdapGLA] After block {i+1}, h dtype: {h.dtype}, shape: {h.shape}")

        out = self.final_conv(h).squeeze(dim=-1)
        print(f"[AdapGLA] Output out dtype: {out.dtype}, shape: {out.shape}")
        return out
#########################################################
# 7. AdapGLD - DCRNN-based (仅改conv_type='sage')
#########################################################
class AdapGLD(GeneralDCRNN):
    def __init__(self, **kwargs):
        super(AdapGLD, self).__init__(**kwargs)

    def forward(self, x, adj_mx, labels=None, batches_seen=None):
        # 确保输入类型为 torch.float32
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)

        print(f"[AdapGLD] Input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"[AdapGLD] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        # 传入 adj_mx -> graph sage aggregator
        adj_mx_list = (adj_mx, adj_mx.T)
        output = super().forward(x, adj_mx_list, labels, batches_seen)

        print(f"[AdapGLD] Output dtype: {output.dtype}, shape: {output.shape}")
        return output

    def __str__(self):
        return 'AdapGLD_sage'


#########################################################
# 8. AdapGLT - T-GCN-based (仅改GraphConv => 'sage')
#########################################################
class AdapGLT(torch.nn.Module):
    def __init__(self, **kwargs):
        super(AdapGLT, self).__init__()

        num_block = kwargs.get('num_block', 2)
        f_in = kwargs.get('input_size', 1)
        c_in = kwargs.get('step_num_in', 12)
        c_out = kwargs.get('step_num_out', 12)
        rnn_hidden_size = kwargs.get('rnn_hidden_size', 64)
        rnn_layer_num = kwargs.get('rnn_layer_num', 1)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        batch_first = kwargs.get('batch_first', True)
        with_res = kwargs.get('with_res', False)
        K = 1  # GraphSAGE

        # 构造 T-GCN 的模块列表
        self.module_list = torch.nn.ModuleList()
        for i in range(num_block):
            tmp_f_in = f_in if i == 0 else rnn_hidden_size
            self.module_list.append(AdapGLBlockT(
                c_in, tmp_f_in, rnn_hidden_size, rnn_layer_num,
                num_cheb_filter, conv_type='sage',
                batch_first=batch_first, with_res=with_res, K=K
            ))

        self.final_conv = torch.nn.Conv2d(
            in_channels=c_in,
            out_channels=c_out,
            kernel_size=(1, rnn_hidden_size)
        )

    def forward(self, x, adj_mx):
        # 确保输入类型为 torch.float32
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)

        print(f"[AdapGLT] Input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"[AdapGLT] Input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        h = x
        for i, block in enumerate(self.module_list):
            h = block(h, adj_mx)
            print(f"[AdapGLT] After block {i+1}, h dtype: {h.dtype}, shape: {h.shape}")

        y = self.final_conv(h).squeeze(-1)  # => (b, c_out, n)
        if x.size(0) == 1:
            y = y.unsqueeze(dim=0)

        print(f"[AdapGLT] Output y dtype: {y.dtype}, shape: {y.shape}")
        return y

    def __str__(self):
        return 'AdapGLT_sage'
 
