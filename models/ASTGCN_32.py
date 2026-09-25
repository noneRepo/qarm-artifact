import math
import torch
import torch.nn.functional as F
import numpy as np

class SpatialAttention(torch.nn.Module):
    def __init__(self, num_nodes, f_in, c_in):
        super(SpatialAttention, self).__init__()
        self.w1 = torch.nn.Conv2d(c_in, 1, 1, bias=False)
        self.w2 = torch.nn.Linear(f_in, c_in, bias=False)
        self.w3 = torch.nn.Parameter(torch.randn(f_in, dtype=torch.float32), requires_grad=True)
        self.vs = torch.nn.Parameter(torch.randn(num_nodes, num_nodes, dtype=torch.float32), requires_grad=True)
        self.bs = torch.nn.Parameter(torch.randn(num_nodes, num_nodes, dtype=torch.float32), requires_grad=True)

        torch.nn.init.kaiming_uniform_(self.vs, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.bs, a=math.sqrt(5))
        torch.nn.init.uniform_(self.w3)

    def forward(self, x):
        # 确保输入为 float32 类型
        x = x.to(torch.float32)
        print(f"SpatialAttention input x dtype: {x.dtype}, shape: {x.shape}")

        y1 = self.w2(self.w1(x).squeeze(dim=1))  # => (b, n, c_in)
        y2 = torch.matmul(x, self.w3)           # => (b, c_in, n)
        product = torch.matmul(y1, y2)          # => (b, n, n)
        y = torch.matmul(self.vs, torch.sigmoid(product + self.bs)) # => (b, n, n)
        y = F.softmax(y, dim=-1)
        print(f"SpatialAttention output y dtype: {y.dtype}, shape: {y.shape}")
        return y

class GraphSAGEConv(torch.nn.Module):
    def __init__(self, input_feature, out_feature):
        super(GraphSAGEConv, self).__init__()
        self.linear = torch.nn.Linear(input_feature, out_feature)

    def forward(self, x, adj_mx):
        # 确保输入为 float32 类型
        x = x.to(torch.float32)
        adj_mx = adj_mx.to(torch.float32)
        print(f"GraphSAGEConv input x dtype: {x.dtype}, shape: {x.shape}")
        print(f"GraphSAGEConv input adj_mx dtype: {adj_mx.dtype}, shape: {adj_mx.shape}")

        x2d = x.reshape(-1, x.shape[2], x.shape[3])  # => (b*c, n, f)
        if adj_mx.dim() == 2:
            adj_expanded = adj_mx.unsqueeze(0).expand(x2d.shape[0], -1, -1)
        else:
            adj_expanded = adj_mx

        aggregated = torch.matmul(adj_expanded, x2d)  # => (b*c, n, f)
        h = torch.relu(self.linear(aggregated))       # => (b*c, n, out_feature)
        h = h.view(x.shape[0], x.shape[1], x.shape[2], -1)  # => (b, c, n, out_feature)
        print(f"GraphSAGEConv output h dtype: {h.dtype}, shape: {h.shape}")
        return h

class TemporalAttention(torch.nn.Module):
    def __init__(self, num_nodes, f_in, c_in):
        super(TemporalAttention, self).__init__()
        self.w1 = torch.nn.Parameter(torch.randn(num_nodes, dtype=torch.float32), requires_grad=True)
        self.w2 = torch.nn.Linear(f_in, num_nodes, bias=False)
        self.w3 = torch.nn.Parameter(torch.randn(f_in, dtype=torch.float32), requires_grad=True)
        self.be = torch.nn.Parameter(torch.randn(1, c_in, c_in, dtype=torch.float32), requires_grad=True)
        self.ve = torch.nn.Parameter(torch.zeros(c_in, c_in, dtype=torch.float32), requires_grad=True)

        torch.nn.init.kaiming_uniform_(self.ve, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.be, a=math.sqrt(5))
        torch.nn.init.uniform_(self.w1)
        torch.nn.init.uniform_(self.w3)

    def forward(self, x):
        # 确保输入为 float32 类型
        x = x.to(torch.float32)
        print(f"TemporalAttention input x dtype: {x.dtype}, shape: {x.shape}")

        y1 = self.w2(torch.matmul(x.transpose(2, 3), self.w1))  # => (b, c_in, n)
        y2 = torch.matmul(x, self.w3).transpose(1, 2)           # => (b, n, c_in)
        product = torch.matmul(y1, y2)                          # => (b, c_in, c_in)
        E = torch.matmul(self.ve, torch.sigmoid(product + self.be)) # => (b, c_in, c_in)
        E = F.softmax(E, dim=-1)
        print(f"TemporalAttention output E dtype: {E.dtype}, shape: {E.shape}")
        return E

class ASTGCNBlock(torch.nn.Module):
    def __init__(self, c_in, f_in, num_cheb_filter, num_time_filter,
                 kernel_size, adj_mx, stride=1, padding=0):
        super(ASTGCNBlock, self).__init__()
        self.adj_mx = adj_mx.to(torch.float32)
        num_nodes = adj_mx.size(-1)

        self.spatial_att = SpatialAttention(num_nodes, f_in, c_in)
        self.graph_sage_conv = GraphSAGEConv(f_in, num_cheb_filter)
        self.temporal_att = TemporalAttention(num_nodes, f_in, c_in)
        self.time_conv = torch.nn.Conv2d(num_cheb_filter, num_time_filter, (1, kernel_size), stride=(1, stride), padding=(0, padding))
        self.residual_conv = torch.nn.Conv2d(f_in, num_time_filter, kernel_size=(1, 1), stride=(1, stride))
        self.ln = torch.nn.LayerNorm(num_time_filter)

    def forward(self, x):
        # 确保输入为 float32 类型
        x = x.to(torch.float32)
        print(f"ASTGCNBlock input x dtype: {x.dtype}, shape: {x.shape}")

        temp_att = self.temporal_att(x)
        x_tat = torch.matmul(temp_att, x.reshape(x.shape[0], x.shape[1], -1)).reshape_as(x)
        spat_att = self.spatial_att(x_tat)
        h_sage = self.graph_sage_conv(x_tat, spat_att)
        time_out = self.time_conv(h_sage.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        x_res = self.residual_conv(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        output = self.ln(F.relu(time_out + x_res))
        print(f"ASTGCNBlock output dtype: {output.dtype}, shape: {output.shape}")
        return output

class ASTGCN(torch.nn.Module):
    def __init__(self, **kwargs):
        super(ASTGCN, self).__init__()
        num_block = kwargs.get('num_block', 2)
        c_in = kwargs.get('step_num_in', 12)
        c_out = kwargs.get('step_num_out', 12)
        f_in = kwargs.get('input_size', 1)
        num_cheb_filter = kwargs.get('num_cheb_filter', 64)
        num_time_filter = kwargs.get('num_time_filter', 64)
        kernel_size = kwargs.get('kernel_size', 3)
        stride = kwargs.get('stride', 1)
        padding = kwargs.get('padding', 0)
        adj_mx_path = kwargs.get('adj_mx_path', None)
        device_name = kwargs.get('device', 'cpu')
        device = torch.device(device_name if torch.cuda.is_available() else 'cpu')

        if adj_mx_path is None:
            raise ValueError('Please set the path of adjacent matrix !')

        adj = np.load(adj_mx_path)
        adj_mx = torch.tensor(adj, dtype=torch.float32, device=device)

        self.blocks = torch.nn.Sequential()
        for i in range(num_block):
            block = ASTGCNBlock(c_in, f_in, num_cheb_filter, num_time_filter,
                                kernel_size, adj_mx, stride, padding)
            self.blocks.add_module(f'block_{i+1}', block)
            c_in = (c_in + 2 * padding - kernel_size) // stride + 1
            f_in = num_time_filter

        self.final_conv = torch.nn.Conv2d(in_channels=c_in,
                                          out_channels=c_out,
                                          kernel_size=(1, num_time_filter))

    def forward(self, x):
        x = x.to(torch.float32)
        print(f"ASTGCN input x dtype: {x.dtype}, shape: {x.shape}")
        y = self.blocks(x)  # =>(b, c_out_conv, n, num_time_filter)
        y = self.final_conv(y).squeeze(-1)  # =>(b, c_out, n)
        print(f"ASTGCN output y dtype: {y.dtype}, shape: {y.shape}")
        return y

