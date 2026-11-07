def propose(weights):
    selected = ((7, 24), (1, 740), (3, 271), (3, 533), (4, 150), (13, 1908), (1, 535), (3, 285))
    replacements = {}
    for layer, neuron in selected:
        name = 'model.layers.%d.mlp.down_proj.weight' % layer
        original = weights[name]
        if original.shape != (1024, 3072):
            raise ValueError('Unexpected down projection shape')
        if name not in replacements:
            replacements[name] = original.copy()
        replacements[name][:, neuron] = original[:, neuron] * np.float32(1.015625)
    changed = sum(int(np.count_nonzero(value != weights[name])) for name, value in replacements.items())
    if changed > 596049:
        raise ValueError('Scalar change budget exceeded')
    return replacements