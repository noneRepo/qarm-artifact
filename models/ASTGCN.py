import math
import torch
import torch.nn.functional as F
import numpy as np

#####################
# 1. SpatialAttention
#####################
class SpatialAttention(torch.nn.Module):
    """ Compute Spatial attention scores.
    
    Args:
        num_nodes: Number of nodes.
        f_in: Number of features.
        c_in: Number of time steps.
    """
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
        # x: (batch_size, c_in, num_nodes, f_in)
        y1 = self.w2(self.w1(x).squeeze(dim=1))  # => (b, n, c_in)
        y2 = torch.matmul(x, self.w3)           # => (b, c_in, n)
        product = torch.matmul(y1, y2)          # => (b, n, n)
        y = torch.matmul(self.vs, torch.sigmoid(product + self.bs)) # => (b, n, n)
        y = F.softmax(y, dim=-1)                # => (b, n, n)
        return y


#####################
# 2. GraphSAGEConv
#####################
class GraphSAGEConv(torch.nn.Module):
    """A simple GraphSAGE mean aggregator: h = ReLU( W * (A @ x) )."""
    def __init__(self, input_feature, out_feature):
        super(GraphSAGEConv, self).__init__()
        self.linear = torch.nn.Linear(input_feature, out_feature)

    def forward(self, x, adj_mx):
        """
        x: (b, c_in, n, f_in)  # 这里要先 reshape or permute to do matmul
        adj_mx: (b, n, n) or (n, n)

        说明:
         - 如果维度是 (n, n)，需要对 batch/time 做一定的展开或广播。
        """
        # 简化处理: 先看 x 形状 => (b, c, n, f)
        b, c, n, f = x.shape
        # flatten batch/time => (b*c, n, f)
        x2d = x.reshape(-1, n, f)  # shape (bc, n, f)

        # 如果 adj_mx 只有 (n, n)，需要扩到 (bc, n, n)
        if adj_mx.dim() == 2:
            adj_expanded = adj_mx.unsqueeze(0).expand(b*c, -1, -1)
        else:
            # 如果 adj_mx 是 (b*c, n, n)，则可直接用
            adj_expanded = adj_mx

        aggregated = torch.matmul(adj_expanded, x2d)  # => (bc, n, f)
        h = torch.relu(self.linear(aggregated))       # => (bc, n, out_feature)
        # reshape back =>(b, c, n, out_feature)
        h = h.view(b, c, n, -1)
        return h


#####################
# 3. TemporalAttention
#####################
class TemporalAttention(torch.nn.Module):
    """Compute Temporal attention scores."""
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
        # x: (b, c_in, n, f_in)
        y1 = self.w2(torch.matmul(x.transpose(2,3), self.w1))  # => (b, c_in, n)
        y2 = torch.matmul(x, self.w3).transpose(1,2)           # => (b, n, c_in)
        product = torch.matmul(y1, y2)                          # => (b, c_in, c_in)
        E = torch.matmul(self.ve, torch.sigmoid(product + self.be)) # => (b, c_in, c_in)
        E = F.softmax(E, dim=-1)
        return E


#####################
# 4. ASTGCNBlock with GraphSAGE
#####################
class ASTGCNBlock(torch.nn.Module):
    """
    One ASTGCN block: 
      (1) TemporalAttention
      (2) SpatialAttention
      (3) GraphSAGEConv
      (4) TimeConv + residual
    """
    def __init__(self, c_in, f_in, num_cheb_filter, num_time_filter,
                 kernel_size, adj_mx, stride=1, padding=0):
        super(ASTGCNBlock, self).__init__()

        self.adj_mx = adj_mx  # shape: (n, n) or K*... if needed
        self._c_out_conv = (c_in + 2*padding - kernel_size)//stride + 1
        _c_out_res = (c_in-1)//stride + 1
        self._res_start = (_c_out_res - self._c_out_conv)//2

        num_nodes = adj_mx.size(-1)
        self.spatial_att = SpatialAttention(num_nodes, f_in, c_in)
        self.graph_sage_conv = GraphSAGEConv(f_in, num_cheb_filter)
        self.temporal_att = TemporalAttention(num_nodes, f_in, c_in)

        self.time_conv = torch.nn.Conv2d(
            in_channels=num_cheb_filter, out_channels=num_time_filter,
            kernel_size=(1, kernel_size), stride=(1,stride),
            padding=(0,padding)
        )
        self.residual_conv = torch.nn.Conv2d(
            in_channels=f_in, out_channels=num_time_filter,
            kernel_size=(1,1), stride=(1,stride)
        )
        self.ln = torch.nn.LayerNorm(num_time_filter)

    def forward(self, x):
        # x: (b, c, n, f)
        b, c, n, f = x.size()

        # 1. Temporal attention
        temp_att = self.temporal_att(x)  # =>(b, c, c)
        x_tat = torch.matmul(temp_att, x.reshape(b,c,-1)).reshape(b,c,n,f)

        # 2. Spatial attention =>(b, n,n)
        spat_att = self.spatial_att(x_tat)
        # => GraphSAGE
        #   shape for x: (b,c,n,f) ; we want to flatten => (b*c, n, f)
        #   spat_att => (b, n, n) => expand => (b*c, n, n)?
        bc = b*c
        x_2d = x_tat.reshape(bc, n, f)
        if spat_att.dim() == 3:
            spat_expanded = spat_att.unsqueeze(1).expand(b, c, n, n).reshape(bc,n,n)
        else:
            # 如果 spat_att是( n,n ),就直接
            spat_expanded = spat_att

        h_sage = self.graph_sage_conv(x_2d, spat_expanded)  # =>(bc,n, out_features)
        # =>(b,c,n,num_cheb_filter)
        h_sage = h_sage.view(b,c,n,-1)

        # 3. time conv
        #   permute =>(b, out_features, n, c)
        time_conv_input = h_sage.permute(0,3,2,1)  # =>(b,num_cheb_filter,n,c)
        time_out = self.time_conv(time_conv_input).permute(0,3,2,1) #(b,c_out_conv,n,num_time_filter)

        # 4. residual
        x_res = self.residual_conv(x.permute(0,3,2,1)).permute(0,3,2,1)
        x_res = x_res[:, self._res_start: self._res_start + self._c_out_conv]

        relu_out = F.relu(time_out + x_res)
        return self.ln(relu_out)


#####################
# 5. ASTGCN main
#####################
class ASTGCN(torch.nn.Module):
    """ASTGCN module, but replaced ChebConv with GraphSAGEConv."""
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

        # 这里假设 adj文件只有 (n, n), 不再是 K阶Cheb
        adj = np.load(adj_mx_path)
        adj_mx = torch.tensor(adj, dtype=torch.float32, device=device)

        self.blocks = torch.nn.Sequential()
        for i in range(num_block):
            block = ASTGCNBlock(c_in, f_in, num_cheb_filter, num_time_filter,
                                kernel_size, adj_mx, stride, padding)
            self.blocks.add_module(f'block_{i+1}', block)
            # 更新 c_in, f_in
            c_in = (c_in + 2*padding - kernel_size)//stride + 1
            f_in = num_time_filter

        self.final_conv = torch.nn.Conv2d(in_channels=c_in,
                                          out_channels=c_out,
                                          kernel_size=(1, num_time_filter))

    def forward(self, x):
        # x shape: (b, step_num_in, num_nodes, input_size)
        y = self.blocks(x)  # =>(b, c_out_conv, n, num_time_filter)
        y = self.final_conv(y).squeeze(-1)  # =>(b, c_out, n)
        return y


