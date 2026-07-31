class Loar:
    def __init__(self, original_layer, rank, alpha):
        super().__init__()
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.rank = rank
        # alpha:缩放系数，Lora对原模型的影响程度，默认16
        self.scaling = alpha / rank
        self.weight = original_layer.weight.detach().clone()
        self.bias = original_layer.bias.detach().clone()
        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.normal_(self.lora_a, mean=0, std=0.01)

    def forward(self, x):
        base_output = F.linear(x, self.weight, self.bias)
        lora_out = x @ self.lora_a.T @ self.lora_b.T * self.scaling
        return base_output + lora_out
