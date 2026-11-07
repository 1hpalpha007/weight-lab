"""Exploratory projection edit. No fitting, gradients, or checkpoint overwrite.

Hypothesis only: a direction derived from reflection-token readout vectors may
contribute to excessive reconsideration. It is not a validated loop feature.
"""
import json
from pathlib import Path

import numpy as np


def apply_edit(model, tokenizer, kind, save_path, strength=1.0):
    import mlx.core as mx
    if kind == 'none':
        return dict(kind='none', weights_changed=0)
    # Read original weights directly. Never use practice answers to fit a vector.
    markers = ['Wait', ' Wait', 'Alternatively', ' Alternatively', 'Hmm', ' Hmm']
    ids = sorted({i for s in markers for i in tokenizer.encode(s, add_special_tokens=False)})
    end_id = tokenizer.convert_tokens_to_ids('</think>')
    head = model.model.embed_tokens.weight if model.args.tie_word_embeddings else model.lm_head.weight
    reflection = np.array(head[mx.array(ids)].astype(mx.float32)).mean(axis=0)
    completion = np.array(head[end_id].astype(mx.float32))
    direction = reflection/(np.linalg.norm(reflection)+1e-12) - completion/(np.linalg.norm(completion)+1e-12)
    direction /= np.linalg.norm(direction)
    ranked = []
    for layer_id, layer in enumerate(model.layers):
        w = np.array(layer.mlp.down_proj.weight.astype(mx.float32))
        coefficients = direction @ w
        cosine = coefficients/(np.linalg.norm(w, axis=0)+1e-12)
        columns = np.argsort(cosine)[-64:]
        ranked.append((float(np.mean(cosine[columns])), layer_id, columns))
    selected = sorted(ranked, reverse=True, key=lambda r:r[0])[:2]
    rng = np.random.default_rng(20261107)
    metadata = dict(kind=kind, strength=strength, markers=markers, token_ids=ids,
        completion_token_id=end_id,
        hypothesis='Unvalidated reflection-token readout direction; not an established causal loop feature.',
        selection='Top two layers by mean positive cosine of their top 64 down-projection columns.',
        control='Random unit direction on identical selected columns, matched to target float32 edit norm per layer.',
        layers=[])
    arrays = {'direction': direction}
    total_changed = 0
    for rank_score, layer_id, columns in selected:
        layer = model.layers[layer_id]
        w_mx = layer.mlp.down_proj.weight
        w = np.array(w_mx.astype(mx.float32))
        original = w[:,columns].copy()
        target_delta = -np.outer(direction, direction @ original)*strength
        delta = target_delta
        if kind == 'random':
            random_direction = rng.normal(size=len(direction)).astype(np.float32)
            random_direction /= np.linalg.norm(random_direction)
            delta = -np.outer(random_direction, random_direction @ original)
            delta *= np.linalg.norm(target_delta)/(np.linalg.norm(delta)+1e-12)
        replacement = mx.array(original+delta).astype(w_mx.dtype)
        # Indexed assignment returns a fresh array; the cached checkpoint is untouched.
        updated = w_mx.at[:,mx.array(columns)].add(replacement-w_mx[:,mx.array(columns)])
        mx.eval(updated)
        layer.mlp.down_proj.weight = updated
        full_after = np.array(updated.astype(mx.float32))
        untouched = np.ones(w.shape[1], dtype=bool)
        untouched[columns] = False
        assert np.array_equal(full_after[:,untouched], w[:,untouched]), 'Edit changed unselected columns'
        actual = full_after[:,columns]
        if kind == 'projection' and strength == 1.0:
            before_projection = np.linalg.norm(direction @ original)
            after_projection = np.linalg.norm(direction @ actual)
            assert after_projection < 0.02*before_projection, 'Projection removal failed'
        changed = int(np.count_nonzero(actual != original))
        total_changed += changed
        arrays[f'layer_{layer_id}_columns'] = columns
        arrays[f'layer_{layer_id}_before'] = original
        arrays[f'layer_{layer_id}_after'] = actual
        metadata['layers'].append(dict(layer=layer_id, selected_columns=columns.tolist(),
            selection_score=rank_score, changed=changed, candidate_elements=original.size,
            actual_delta_norm=float(np.linalg.norm(actual-original)),
            relative_selected_delta_norm=float(np.linalg.norm(actual-original)/(np.linalg.norm(original)+1e-12))))
    metadata['weights_changed'] = total_changed
    metadata['percent_of_596049920_parameters'] = 100*total_changed/596049920
    np.savez_compressed(Path(save_path)/'patch.npz', **arrays)
    (Path(save_path)/'patch.json').write_text(json.dumps(metadata,indent=2))
    return metadata
