import torch
from torch import nn

BATCH_SIZE = 128


class TwoLayerMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class PredictDigit(TwoLayerMLP):
    def forward(self, x):
        return super().forward(x).argmax(dim=1)


model = PredictDigit().eval()


def sample_batch():
    return torch.zeros((BATCH_SIZE, 1, 28, 28), dtype=torch.float32)


def place_model(device, module, load_weights, load_batch):
    alice = device("P1")
    bob = device("P2")
    spu = device("SPU")
    alice_params = alice(load_weights)()
    bob_images = bob(load_batch)()
    return spu(module)(alice_params, bob_images)


def program(device, load_weights=model.state_dict, load_batch=sample_batch):
    return place_model(device, model, load_weights, load_batch)


if __name__ == "__main__":
    import json

    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from spu.utils import distributed as ppd

    # 在 SPU 源码仓库的示例环境中运行，三个节点已按同一份配置启动。
    with open("3pc.json") as f:
        config = json.load(f)

    ppd.init(config["nodes"], config["devices"], framework=ppd.Framework.EXP_TORCH)

    def load_weights():
        # 文件只需存在于 Alice 的节点上。
        state = torch.load("mnist_mlp.pt", map_location="cpu", weights_only=True)
        return {name: tensor.detach().numpy() for name, tensor in state.items()}

    def load_batch():
        # 沿用前面示例的预处理，标签不参与推理。
        dataset = datasets.MNIST(
            "data", train=False, download=True, transform=transforms.ToTensor()
        )
        images, _ = next(iter(DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)))
        return images.numpy()

    secret_digits = program(ppd.device, load_weights, load_batch)
    bob = ppd.device("P2")
    bob_digits = bob(lambda digits: digits)(secret_digits)
