"""Align physical training rows across both stages of pooled global IV inference."""
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest

DonorLayout = dict[str, list[list[NDArray[np.int64]]]]

_RETRAIN = ('Cannot identify the training rows shared by the fitted IV stages. '
            'Retrain the IV forests to compute joint global standard errors.')


def iv_donor_layout(first_stage: 'ModifiedCausalForest', reduced_form: 'ModifiedCausalForest', *,
                    additional: bool) -> DonorLayout:
    """Return row identities indexed by stage, chunk, then requested estimation round."""
    stages = {'firststage': first_stage.forest, 'reducedform': reduced_form.forest}
    rounds = 2 if additional else 1
    layout = {}
    missing = stored = False
    for name, forests in stages.items():
        layout[name] = []
        for chunk in forests:
            if chunk is None or len(chunk) < rounds:
                raise ValueError(_RETRAIN)
            ids = []
            for forest in chunk[:rounds]:
                if forest is None:
                    raise ValueError(_RETRAIN)
                values = forest.get('iv_donor_ids')
                if values is None:
                    missing = True
                else:
                    stored = True
                    if (not isinstance(values, np.ndarray) or values.dtype != np.int64
                            or values.shape != (len(forest['y_train_df']),)):
                        raise ValueError(_RETRAIN)
                    ids.append(values)
            layout[name].append(ids)
    if not missing:
        return layout
    if stored:
        raise ValueError(_RETRAIN)

    # Legacy regular donors are disjoint between stages and, for unique indices, across chunks.
    offset = 0
    for name, forests in stages.items():
        frames = [chunk[0]['y_train_df'] for chunk in forests]
        indices = [df.index for df in frames]
        if len(indices) > 1 and not indices[0].append(indices[1:]).is_unique:
            # Label-based chunk selection could repeat physical observations in older fits.
            raise ValueError(_RETRAIN)
        for block, frame in zip(layout[name], frames):
            block.append(np.arange(offset, offset + len(frame), dtype=np.int64))
            offset += len(frame)
    if not additional:
        return layout

    # The first-stage forest uses the same construction sample for building and filling.
    # Reduced-form reversed donors come from that same construction sample as well.
    first = stages['firststage']
    n_tree = sum(len(chunk[0]['y_train_df']) for chunk in first)
    instrument = np.empty(n_tree, dtype=first[0][0]['d_train_df'].to_numpy().dtype)
    for name, forests in stages.items():
        tree_rows = np.arange(n_tree, dtype=np.int64)
        fill_rows = tree_rows.copy() if name == 'firststage' else None
        if len(forests) > 1:
            # Legacy train_forest shuffled construction indices, then filling indices with this RNG.
            rng = np.random.default_rng(9324561)
            rng.shuffle(tree_rows)
            if fill_rows is not None:
                rng.shuffle(fill_rows)
        if fill_rows is not None:
            for forest, block, rows in zip(forests, layout[name],
                                           np.array_split(fill_rows, len(forests))):
                observed = forest[0]['d_train_df'].to_numpy().reshape(-1)
                if len(observed) != len(rows):
                    raise ValueError(_RETRAIN)
                block[0] = rows
                instrument[rows] = observed
        for forest, block, rows in zip(forests, layout[name],
                                       np.array_split(tree_rows, len(forests))):
            observed = forest[1]['d_train_df'].to_numpy().reshape(-1)
            if len(forest[1]['y_train_df']) != len(rows) or not np.array_equal(
                    observed, instrument[rows]):
                raise ValueError(_RETRAIN)
            block.append(rows)
    return layout
