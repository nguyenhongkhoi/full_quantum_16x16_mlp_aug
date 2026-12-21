"""S1 model and checkpoint configuration."""
from .moe.model import MoEQCNN

S1 = dict(front="qconv4x3", front_readout="linear", expert_head="samebasis",
          orders=["row", "column", "morton"], side_level=32, router="quantum",
          router_source="encoder", router_grid=[4, 4], router_qubits=8, router_layers=1,
          router_ansatz="se", router_init_scale=0.01, mix="logits", gate_noise=0.0,
          share_gates=False, share_final=False, router_detach=False, bond=1, dropout=0.0)


def build_model(cfg: dict) -> MoEQCNN:
    for key, expected in S1.items():
        value = cfg.get(key, expected)
        if isinstance(expected, list):
            value = list(value)
        if value != expected:
            raise ValueError(f"S1 requires {key}={expected!r}, got {value!r}")
    return MoEQCNN()
