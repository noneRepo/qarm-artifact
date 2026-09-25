# import math
# import torch
# import torch.nn.functional as F
# import numpy as np

# from .ASTGCN import TemporalAttention   # 仅用到TemporalAttention
# from .DCRNN import GeneralDCRNN, DCGRULayer


# #########################################################
# # 1. 替换 GraphConv: 用 GraphSAGE 逻辑代替 cheb_conv/gcn_conv
# #########################################################
# class GraphConv(torch.nn.Module):
#     r"""
#     Graph Convolution with self feature modeling.

#     [原本: conv_type='cheb' or 'gcn'] 
#     [现在: 不再做多阶 Chebyshev，而使用 GraphSAGE 近似]

#     Args:
#         f_in:      input size.
#         out_feat:  output size (num_cheb_filter).
#         conv_type: 现在可统一写 'sage', 不再做cheb/gcn区分.
#         activation: default relu.
#         with_self: 是否保留自连接（类似 skip connection in GCN）
#     """
#     def __init__(self, f_in, num_cheb_filter, conv_type='sage', **kwargs):
#         super(GraphConv, self).__init__()
#         # 不需要 K 多阶了, 只在 "cheb" 时会K=3, 这里GraphSAGE可视作K=1(一阶邻居).
#         self.K = 1  
#         self.with_self = kwargs.get('with_self', True)

#         # 对邻居聚合后的特征做线性变换
#         self.linear_neighbor = torch.nn.Linear(f_in, num_cheb_filter, bias=False)
#         # 如果 with_self=True, 还要对自身特征做线性变换
#         if self.with_self:
#             self.linear_self = torch.nn.Linear(f_in, num_cheb_filter, bias=False)

#         self.activation = kwargs.get('activation', torch.relu)

#     def graph_sage_conv(self, x, adj_mx):
#         """
#         实现最简单的 GraphSAGE mean聚合:
#           neighbor_h = adj_mx @ x  (形状对齐后)
#           h = linear_neighbor(neighbor_h) + (optionally) linear_self(x)
#           h = activation(h)
#         x: (batch_size * time_step, num_nodes, f_in) 
#         adj_mx: (num_nodes, num_nodes) or (batch_size, num_nodes, num_nodes)
#         """
#         # neighbor
#         neighbor_h = torch.matmul(adj_mx, x)  # (b*t, n, f_in) or (n, f_in) 视情况
#         h = self.linear_neighbor(neighbor_h)
#         if self.with_self:
#             self_h = self.linear_self(x)
#             h = h + self_h
#         if self.activation:
#             h = self.activation(h)
#         return h

#     def forward(self, x, adj_mx):
#         """
#         x: (batch_size * time_steps, num_nodes, f_in)
#         adj_mx: (num_nodes, num_nodes) or same batch dimension
#         """
#         return self.graph_sage_conv(x, adj_mx)


# #########################################################
# # 2. GraphLearn(不变) - 自适应图学习
# #########################################################
# class GraphLearn(torch.nn.Module):
#     """
#     Graph Learning Modoel for AdapGL.
#     保持不变
#     """
#     def __init__(self, num_nodes, init_feature_num):
#         super(GraphLearn, self).__init__()
#         self.epsilon = 1 / num_nodes * 0.5
#         self.beta = torch.nn.Parameter(
#             torch.rand(num_nodes, dtype=torch.float32),
#             requires_grad=True
#         )
#         self.w1 = torch.nn.Parameter(
#             torch.zeros((num_nodes, init_feature_num), dtype=torch.float32),
#             requires_grad=True
#         )
#         self.w2 = torch.nn.Parameter(
#             torch.zeros((num_nodes, init_feature_num), dtype=torch.float32),
#             requires_grad=True
#         )
#         self.attn = torch.nn.Conv2d(2, 1, kernel_size=1)

#         torch.nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
#         torch.nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))

#     def forward(self, adj_mx):
#         new_adj_mx = torch.mm(self.w1, self.w2.T) - torch.mm(self.w2, self.w1.T)
#         new_adj_mx = torch.relu(new_adj_mx + torch.diag(self.beta))
#         attn = torch.sigmoid(self.attn(torch.stack((new_adj_mx, adj_mx), dim=0).unsqueeze(dim=0)).squeeze())
#         new_adj_mx = attn * new_adj_mx + (1. - attn) * adj_mx
#         d = new_adj_mx.sum(dim=1) ** (-0.5)
#         new_adj_mx = torch.relu(d.view(-1, 1) * new_adj_mx * d - self.epsilon)
#         d = new_adj_mx.sum(dim=1) ** (-0.5)
#         new_adj_mx = d.view(-1, 1) * new_adj_mx * d
#         return new_adj_mx


# #########################################################
# # 3. ChannelAttention(不变)
# #########################################################
# class ChannelAttention(torch.nn.Module):
#     def __init__(self, c_in):
#         super(ChannelAttention, self).__init__()
#         self.r = 0.5
#         hidden_size = int(c_in / self.r)
#         self.w1 = torch.nn.Linear(c_in, hidden_size, bias=False)
#         self.w2 = torch.nn.Linear(hidden_size, c_in, bias=False)

#     def forward(self, x):
#         # x: (b, c, n, f) => mean over n,f => (b, c)
#         y = x.mean(dim=(-1, -2))
#         y = torch.sigmoid(self.w2(torch.relu(self.w1(y))))
#         return y.unsqueeze(dim=-1)


# #########################################################
# # 4. AdapGLBlockT - 仅将 cheb 改为 GraphConv(sage)
# #########################################################
# class AdapGLBlockT(torch.nn.Module):
#     r"""
#     One block of T-GCN in AdapGL.
#     这里把 GraphConv 内部用的是 "sage".
#     """
#     def __init__(self, c_in, f_in, rnn_hidden_size, rnn_layer_num, num_cheb_filter,
#                  conv_type, batch_first=True, with_res=False, K=3):
#         super(AdapGLBlockT, self).__init__()
#         self.with_res = with_res
#         self.batch_first = batch_first
#         self.rnn_hidden_size = rnn_hidden_size
#         self.rnn_layer_num = rnn_layer_num

#         # DCRNN or DCGRU (unchanged)
#         self.rnn = DCGRULayer(num_cheb_filter, rnn_hidden_size, rnn_layer_num, use_gc=False)
#         self.temporal_att = ChannelAttention(c_in)

#         # 这里 graph_conv 不再区分 gcn/cheb, 直接当sage
#         self.graph_conv_1 = GraphConv(f_in, num_cheb_filter // 2,
#                                       conv_type='sage', K=1, activation=None,
#                                       with_self=False)
#         self.graph_conv_2 = GraphConv(f_in, num_cheb_filter // 2,
#                                       conv_type='sage', K=1, activation=None,
#                                       with_self=False)

#         self.layer_norm = torch.nn.LayerNorm(num_cheb_filter)

#     def graph_conv(self, x, adj_mx):
#         b, c, n_d, f_in = x.size()
#         # reshape => (b*c, n_d, f_in)
#         x2d = x.reshape(-1, n_d, f_in)
#         # graph_conv_1 => aggregator(A * x2d)
#         h1 = self.graph_conv_1(x2d, adj_mx).reshape(b, c, n_d, -1)
#         h2 = self.graph_conv_2(x2d, adj_mx.transpose(0, 1)).reshape(b, c, n_d, -1)
#         h = torch.cat((h1, h2), dim=-1)
#         return h

#     def recursive_passing(self, x):
#         # same as original
#         if self.batch_first:
#             x = x.transpose(0, 1)
#         hx = torch.zeros((self.rnn_layer_num,)+ x.size()[1:-1]+(self.rnn_hidden_size,),
#                          dtype=x.dtype, device=x.device)
#         hy = []
#         for t in range(x.size(0)):
#             h, hx = self.rnn(x[t], hx, adj_mx_list=None)
#             hy.append(h)
#         hy = torch.stack(hy).transpose(0, 1)
#         return hy

#     def forward(self, x, adj_mx):
#         # 1. GraphSAGE
#         h = self.graph_conv(x, adj_mx)
#         h = torch.relu(h)
#         # 2. RNN
#         h = self.recursive_passing(h)
#         # 3. ChannelAtt
#         b, c, n, f = h.size()
#         h_tat = self.temporal_att(h)  # shape (b,c,1)
#         # broadcast =>(b,c,n,f)
#         h = (h.view(b,c,-1) * h_tat).reshape(b,c,n,f)
#         h = self.layer_norm(h)
#         if not self.batch_first:
#             h = h.transpose(0,1)
#         return h


# #########################################################
# # 5. AdapGLBlockA - 同理把 cheb => 'sage'
# #########################################################
# class AdapGLBlockA(torch.nn.Module):
#     r"""
#     One AdapGL block of A-GCN
#     """
#     def __init__(self, c_in, f_in, num_nodes, num_cheb_filter,
#                  num_time_filter, kernel_size, conv_type, K=3):
#         super(AdapGLBlockA, self).__init__()
#         self.padding = (kernel_size - 1) // 2

#         # 2个GraphConv(正/反)
#         self.graph_conv_p = GraphConv(f_in, num_cheb_filter//2,
#                                       conv_type='sage', K=1, activation=None,
#                                       with_self=False)
#         self.graph_conv_n = GraphConv(f_in, num_cheb_filter//2,
#                                       conv_type='sage', K=1, activation=None,
#                                       with_self=False)

#         self.temporal_att = TemporalAttention(num_nodes, f_in, c_in)
#         self.time_conv = torch.nn.Conv2d(
#             in_channels=num_cheb_filter,
#             out_channels=num_time_filter,
#             kernel_size=(1, kernel_size),
#             padding=(0, self.padding)
#         )
#         self.residual_conv = torch.nn.Conv2d(
#             in_channels=f_in,
#             out_channels=num_time_filter,
#             kernel_size=(1, 1)
#         )
#         self.ln = torch.nn.LayerNorm(num_time_filter)

#     def forward(self, x, adj_mx):
#         b, c, n_d, f = x.size()
#         # 1. Temporal att
#         temporal_att = self.temporal_att(x)  # shape (b,c,c)
#         x_tat = torch.matmul(temporal_att, x.view(b, c, -1)).view(b, c, n_d, f)

#         # 2. GraphSAGE(正反)
#         x_2d = x_tat.view(-1, n_d, f)
#         hp = self.graph_conv_p(x_2d, adj_mx).view(b, c, n_d, -1)
#         hn = self.graph_conv_n(x_2d, adj_mx.transpose(0,1)).view(b, c, n_d, -1)
#         h = torch.relu(torch.cat((hp, hn), dim=-1))  # =>(b, c, n, num_cheb_filter)

#         # 3. Time Conv
#         h = self.time_conv(h.transpose(1,3)).transpose(1,3)
#         # residual
#         h_res = self.residual_conv(x.transpose(1,3)).transpose(1,3)
#         h = torch.relu(h + h_res)
#         return self.ln(h)


# #########################################################
# # 6. AdapGLA
# #########################################################
# class AdapGLA(torch.nn.Module):
#     """
#     AdapGLA with GraphSAGE:
#     """
#     def __init__(self, **kwargs):
#         super(AdapGLA, self).__init__()
#         num_block = kwargs.get('num_block', 2)
#         num_nodes = kwargs.get('num_nodes', None)
#         c_in = kwargs.get('step_num_in', 12)
#         c_out = kwargs.get('step_num_out', 12)
#         f_in = kwargs.get('input_size', 1)
#         kernel_size = kwargs.get('kernel_size', 3)
#         num_time_filter = kwargs.get('num_time_filter', 64)
#         num_cheb_filter = kwargs.get('num_cheb_filter', 64)
#         conv_type = 'sage'    # 直接写死 'sage'
#         K = 1                 # GraphSAGE只用1阶聚合

#         self.block_list = torch.nn.ModuleList()
#         for i in range(num_block):
#             tmp_f_in = f_in if i==0 else num_time_filter
#             self.block_list.append(AdapGLBlockA(
#                 c_in, tmp_f_in, num_nodes, num_cheb_filter,
#                 num_time_filter, kernel_size, conv_type, K=K
#             ))

#         self.final_conv = torch.nn.Conv2d(c_in, c_out, (1, num_time_filter))

#     def forward(self, x, adj_mx):
#         h = x
#         for net_block in self.block_list:
#             h = net_block(h, adj_mx)
#         out = self.final_conv(h).squeeze(dim=-1)  # =>(b, c_out, n)
#         return out

#     def __str__(self):
#         return 'AdapGLA_sage'


# #########################################################
# # 7. AdapGLD - DCRNN-based (仅改conv_type='sage')
# #########################################################
# class AdapGLD(GeneralDCRNN):
#     def __init__(self, **kwargs):
#         super(AdapGLD, self).__init__(**kwargs)

#     def forward(self, x, adj_mx, labels=None, batches_seen=None):
#         # 传入 adj_mx  -> graph sage aggregator
#         adj_mx_list = (adj_mx, adj_mx.T)
#         return super().forward(x, adj_mx_list, labels, batches_seen)

#     def __str__(self):
#         return 'AdapGLD_sage'


# #########################################################
# # 8. AdapGLT - T-GCN-based (仅改GraphConv => 'sage')
# #########################################################
# class AdapGLT(torch.nn.Module):
#     def __init__(self, **kwargs):
#         super(AdapGLT, self).__init__()

#         num_block = kwargs.get('num_block', 2)
#         f_in = kwargs.get('input_size', 1)
#         c_in = kwargs.get('step_num_in', 12)
#         c_out = kwargs.get('step_num_out', 12)
#         rnn_hidden_size = kwargs.get('rnn_hidden_size', 64)
#         rnn_layer_num = kwargs.get('rnn_layer_num', 1)
#         num_cheb_filter = kwargs.get('num_cheb_filter', 64)
#         batch_first = kwargs.get('batch_first', True)
#         with_res = kwargs.get('with_res', False)
#         K = 1    # GraphSAGE

#         self.module_list = torch.nn.ModuleList()
#         for i in range(num_block):
#             tmp_f_in = f_in if i == 0 else rnn_hidden_size
#             self.module_list.append(AdapGLBlockT(
#                 c_in, tmp_f_in, rnn_hidden_size, rnn_layer_num,
#                 num_cheb_filter, conv_type='sage',
#                 batch_first=batch_first, with_res=with_res, K=K
#             ))

#         self.final_conv = torch.nn.Conv2d(
#             in_channels=c_in,
#             out_channels=c_out,
#             kernel_size=(1, rnn_hidden_size)
#         )

#     def forward(self, x, adj_mx):
#         h = x
#         for block in self.module_list:
#             h = block(h, adj_mx)
#         y = self.final_conv(h).squeeze(-1)  # => (b, c_out, n)
#         if x.size(0) == 1:
#             y = y.unsqueeze(dim=0)
#         return y

#     def __str__(self):
#         return 'AdapGLT_sage'
import math
import torch
import torch.nn.functional as F
import numpy as np

from .ASTGCN import TemporalAttention   # 仅用到TemporalAttention
from .DCRNN import GeneralDCRNN, DCGRULayer

#########################################################
# 1. GraphConv 替换为 GraphSAGE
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

    def forward(self, x, adj_mx):
        neighbor_h = torch.matmul(adj_mx, x)
        h = self.linear_neighbor(neighbor_h)
        if self.with_self:
            h = h + self.linear_self(x)
        return self.activation(h) if self.activation else h

#########################################################
# 2. GraphLearn - 自适应图学习
#########################################################
class GraphLearn(torch.nn.Module):
    def __init__(self, num_nodes, init_feature_num):
        super(GraphLearn, self).__init__()
        self.epsilon = 1 / num_nodes * 0.5
        self.beta = torch.nn.Parameter(torch.rand(num_nodes, dtype=torch.float32), requires_grad=True)
        self.w1 = torch.nn.Parameter(torch.zeros((num_nodes, init_feature_num), dtype=torch.float32), requires_grad=True)
        self.w2 = torch.nn.Parameter(torch.zeros((num_nodes, init_feature_num), dtype=torch.float32), requires_grad=True)
        self.attn = torch.nn.Conv2d(2, 1, kernel_size=1)

        torch.nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))

    def forward(self, adj_mx):
        new_adj_mx = torch.mm(self.w1, self.w2.T) - torch.mm(self.w2, self.w1.T)
        new_adj_mx = torch.relu(new_adj_mx + torch.diag(self.beta))
        attn = torch.sigmoid(self.attn(torch.stack((new_adj_mx, adj_mx), dim=0).unsqueeze(dim=0)).squeeze())
        new_adj_mx = attn * new_adj_mx + (1. - attn) * adj_mx.detach()
        d = new_adj_mx.sum(dim=1) ** (-0.5)
        return d.view(-1, 1) * torch.relu(d.view(-1, 1) * new_adj_mx * d - self.epsilon) * d

#########################################################
# 3. AdapGLBlockA - GraphSAGE + MHA
#########################################################
class AdapGLBlockA(torch.nn.Module):
    def __init__(self, c_in, f_in, num_nodes, num_cheb_filter, num_time_filter, kernel_size, conv_type):
        super(AdapGLBlockA, self).__init__()
        self.padding = (kernel_size - 1) // 2
        self.graph_conv_p = GraphConv(f_in, num_cheb_filter // 2, conv_type=conv_type)
        self.graph_conv_n = GraphConv(f_in, num_cheb_filter // 2, conv_type=conv_type)
        self.temporal_mha = torch.nn.MultiheadAttention(embed_dim=num_cheb_filter, num_heads=4, dropout=0.1)
        self.temporal_ln = torch.nn.LayerNorm(num_cheb_filter)
        self.time_conv = torch.nn.Conv2d(num_cheb_filter, num_time_filter, (1, kernel_size), padding=(0, self.padding))
        self.residual_conv = torch.nn.Conv2d(f_in, num_time_filter, (1, 1))
        self.ln = torch.nn.LayerNorm(num_time_filter)

    def forward(self, x, adj_mx):
        b, c, n_d, f = x.size()
        x_2d = x.view(-1, n_d, f)
        hp = self.graph_conv_p(x_2d, adj_mx).view(b, c, n_d, -1)
        hn = self.graph_conv_n(x_2d, adj_mx.T).view(b, c, n_d, -1)
        h = torch.relu(torch.cat((hp, hn), dim=-1))

        h_permuted = h.permute(2, 0, 1, 3).reshape(n_d, b * c, -1)
        h_mha, _ = self.temporal_mha(h_permuted, h_permuted, h_permuted)
        h_ln = self.temporal_ln(h_mha)
        h_restored = h_ln.view(n_d, b, c, -1).permute(1, 2, 0, 3)
        h_time_conv = self.time_conv(h_restored.transpose(1, 3)).transpose(1, 3)
        h_res = self.residual_conv(x.transpose(1, 3)).transpose(1, 3)
        return self.ln(torch.relu(h_time_conv + h_res))

#########################################################
# 4. AdapGLA
#########################################################
class AdapGLA(torch.nn.Module):
    def __init__(self, **kwargs):
        super(AdapGLA, self).__init__()
        num_block = kwargs.get('num_block', 2)
        num_nodes = kwargs.get('num_nodes', None)
        c_in = kwargs.get('step_num_in', 12)
        f_in = kwargs.get('input_size', 1)
        num_time_filter = kwargs.get('num_time_filter', 64)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        conv_type = kwargs.get('conv_type', 'sage')

        self.block_list = torch.nn.ModuleList()
        for i in range(num_block):
            self.block_list.append(AdapGLBlockA(c_in, f_in if i == 0 else num_time_filter, num_nodes,
                                                num_cheb_filter, num_time_filter, 3, conv_type))
        self.final_conv = torch.nn.Conv2d(num_time_filter, 1, (1, 1))

    def forward(self, x, adj_mx):
        h = x
        for net_block in self.block_list:
            h = net_block(h, adj_mx)
        return self.final_conv(h).squeeze(dim=-1)

    def __str__(self):
        return 'AdapGLA_sage'

#########################################################
# 5. AdapGLT - T-GCN-based (仅改GraphConv => 'sage')
#########################################################
class AdapGLT(torch.nn.Module):
    def __init__(self, **kwargs):
        super(AdapGLT, self).__init__()

        num_block = kwargs.get('num_block', 2)
        f_in = kwargs.get('input_size', 1)
        c_in = kwargs.get('step_num_in', 12)
        c_out = kwargs.get('step_num_out', 12)
        rnn_hidden_size = kwargs.get('rnn_hidden_size', 64)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        batch_first = kwargs.get('batch_first', True)

        conv_type = kwargs.get('conv_type', 'sage')

        self.module_list = torch.nn.ModuleList()
        for i in range(num_block):
            self.module_list.append(AdapGLBlockT(
                c_in, f_in if i == 0 else rnn_hidden_size, rnn_hidden_size, 1,
                num_cheb_filter, conv_type=conv_type, batch_first=batch_first
            ))

        self.final_conv = torch.nn.Conv2d(c_in, c_out, (1, rnn_hidden_size))

    def forward(self, x, adj_mx):
        h = x
        for block in self.module_list:
            h = block(h, adj_mx)
        return self.final_conv(h).squeeze(-1)

    def __str__(self):
        return 'AdapGLT_sage'


#########################################################
# 6. AdapGLA
#########################################################
class AdapGLA(torch.nn.Module):
    def __init__(self, **kwargs):
        super(AdapGLA, self).__init__()
        num_block = kwargs.get('num_block', 2)
        num_nodes = kwargs.get('num_nodes', None)
        c_in = kwargs.get('step_num_in', 12)
        c_out = kwargs.get('step_num_out', 12)
        output_size = kwargs.get('output_size', c_out)
        f_in = kwargs.get('input_size', 1)
        kernel_size = kwargs.get('kernel_size', 3)
        num_time_filter = kwargs.get('num_time_filter', 64)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        conv_type = kwargs.get('conv_type', 'gcn')

        activation = kwargs.get('activation', 'relu')
        activation = getattr(torch, activation)

        self.block_list = torch.nn.ModuleList()
        for i in range(num_block):
            temp_h = f_in if i == 0 else num_time_filter
            self.block_list.append(AdapGLBlockA(
                c_in, temp_h, num_nodes, num_cheb_filter,
                num_time_filter, kernel_size, conv_type
            ))
        c_in = kwargs.get('step_num_in', 12)
        self.final_conv = torch.nn.Conv2d(c_in, output_size, (1, num_time_filter))
        # self.final_conv = torch.nn.Conv2d(240, c_out, (1, num_time_filter))

    def forward(self, x, adj_mx):
        h = x
        for net_block in self.block_list:
            h = net_block(h, adj_mx)
        out = self.final_conv(h).squeeze(dim=-1)
        return out

    def __str__(self):
        return 'AdapGLA'


#########################################################
# 7. AdapGLD - DCRNN-based (仅改conv_type='sage')
#########################################################
class AdapGLD(GeneralDCRNN):
    def __init__(self, **kwargs):
        super(AdapGLD, self).__init__(**kwargs)

    def forward(self, x, adj_mx, labels=None, batches_seen=None):
        # 传入 adj_mx  -> graph sage aggregator
        adj_mx_list = (adj_mx, adj_mx.T)
        return super().forward(x, adj_mx_list, labels, batches_seen)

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
        K = 1    # GraphSAGE

