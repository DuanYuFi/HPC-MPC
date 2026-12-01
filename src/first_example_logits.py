"""Compile the logits of the same network used for digit prediction."""
from first_example import TwoLayerMLP, model, place_model, sample_batch


def program(device):
    return place_model(device, TwoLayerMLP().eval(), model.state_dict, sample_batch)
