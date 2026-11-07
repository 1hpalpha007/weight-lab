def propose(weights):
    gate_key = 'model.layers.26.mlp.gate_proj.weight'
    up_key = 'model.layers.26.mlp.up_proj.weight'
    gate = weights[gate_key]
    up = weights[up_key]
    if gate.shape != (3072, 1024) or up.shape != (3072, 1024):
        raise ValueError('Unexpected Qwen3 MLP shapes')
    new_gate = gate.copy()
    new_up = up.copy()
    scale = np.float32(1.0625)
    new_gate[648, :] = gate[648, :] * scale
    new_up[648, :] = up[648, :] / scale
    return {gate_key: new_gate, up_key: new_up}