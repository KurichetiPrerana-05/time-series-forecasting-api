def select_best(results: dict) -> str:
    """
    Return the name of the model with the lowest MAE.

    FIX 1: original one-liner had no guard against the case where ALL models
    failed (every value is np.inf).  In that situation min() still works but
    we should warn the caller so they can decide how to handle it.

    FIX 2: added filtering out of None-valued entries — a failed model is
    stored as (None, np.inf) in main.py, but defensive coding here avoids
    KeyError / TypeError if the caller passes something slightly different.
    """
    valid = {k: v for k, v in results.items() if v is not None}

    if not valid:
        raise ValueError("No valid model results to select from.")

    best = min(valid, key=valid.get)

    import math
    if math.isinf(valid[best]):
        raise ValueError(
            "All models failed (MAE = inf). Check training errors above."
        )

    return best