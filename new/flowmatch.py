import torch
import torch.nn as nn


class FlowMatch(nn.Module):
    def __init__(self, vector_field_net: nn.Module):
        super().__init__()
        self.vector_field_net = vector_field_net

    def compute_loss(self, x_1):
        batch_size = x_1.size(0)
        x_0 = torch.randn_like(x_1)
        t = torch.randn(batch_size)
        view_shape = [batch_size] + [1] * (x_1.size(1) - 1)
        t_expand = t.view(*view_shape)
        x_t = (1.0 - t_expand) * x_1 + t_expand * x_0
        target_vector = x_1 - x_0
        predict_vector = self.vector_field_net(x_t, t)
        loss = torch.mean((target_vector - predict_vector) ** 2)
        return loss

    def sample(self, shape, steps):
        x_t = torch.randn(shape)
        dt = 1.0 / steps
        for i in range(steps):
            t_val = i / steps
            t = torch.full((shape[0],), t_val)
            vt = self.vector_field_net(x_t, t)
            x_t += dt * vt
        return x_t
