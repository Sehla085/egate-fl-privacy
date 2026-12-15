from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import flwr as fl


class EGateBackboneNet(nn.Module):
    """
    Opacus DP-SGD uyumlu (GroupNorm kullanan) hafif omurga + yerel siniflandirma basligi.
    FedFace yaklasimina uygun olarak yalnizca 'backbone' parametreleri paylasilir.
    """
    def __init__(self, emb_dim=512, num_local_classes=20):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, emb_dim),
        )
        self.local_head = nn.Linear(emb_dim, num_local_classes)

    def forward(self, x):
        emb = self.backbone(x)
        logits = self.local_head(emb)
        return logits, emb


class EGateFlowerClient(fl.client.NumPyClient):
    def __init__(self, gate_id: int):
        self.gate_id = gate_id
        self.model = EGateBackboneNet()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.backbone.state_dict().items()]

    def set_parameters(self, parameters):
        keys = list(self.model.backbone.state_dict().keys())
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in zip(keys, parameters)})
        self.model.backbone.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        # Yerel ince ayar (E=5 epoch) iskelet dongusu
        x_dummy = torch.randn(16, 3, 112, 112)
        y_dummy = torch.randint(0, 20, (16,))
        for _ in range(5):
            self.optimizer.zero_grad()
            logits, _ = self.model(x_dummy)
            loss = self.criterion(logits, y_dummy)
            loss.backward()
            self.optimizer.step()
        return self.get_parameters(config={}), 16, {"gate_id": self.gate_id}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.15, 16, {"eer_estimate": 0.0195}


def client_fn(cid: str):
    return EGateFlowerClient(gate_id=int(cid) + 1).to_client()


if __name__ == "__main__":
    print("Flower 10 Sanal e-Gate + FedAvg Merkez Sunucu Iskeleti Baslatiliyor...")
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=10,
        min_evaluate_clients=10,
        min_available_clients=10,
    )
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=10,
        config=fl.server.ServerConfig(num_rounds=2),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )
    print("Simulasyon basariyla tamamlandi. Tur sayisi:", len(history.losses_distributed))