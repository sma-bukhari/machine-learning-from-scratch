from model import matvec

def rescale_predictions(preds, scaling, param1, param2):
    """Rescale predictions from standardized space back to original.
    
    For minmax: param1=min, param2=max
    For zscore: param1=mean, param2=std
    """
    # Input safety checks
    if preds is None or not isinstance(preds, list):
        raise ValueError("preds must be a list of numbers.")
    if scaling not in ['minmax', 'zscore', None]:
        raise ValueError("scaling must be 'minmax', 'zscore', or None.")
    
    if scaling == 'minmax':
        rescaled = [p * (param2 - param1) + param1 for p in preds]
    elif scaling == 'zscore':
        rescaled = [p * param2 + param1 for p in preds]
    else:
        rescaled = preds[:]  # no scaling
    
    # Handle negative or invalid values after unscaling
    safe_preds = []
    for p in rescaled:
        if not isinstance(p, (int, float)) or p != p:  # NaN check
            p = 0
        elif p < 0:
            p = 0
        safe_preds.append(p)

    
    return safe_preds

def predict(X, w):
    # X: m x n, w: length n x 1 -> returns vector length m
    return matvec(X, w)


# small demo
if __name__ == '__main__':
    # model: y = 0.5 + 2.0*x0 + -1.0*x1
    weights = [0.5, 2.0, -1.0]
    preprocessing = {
        'categorical_mappings': {1: {'Yes': 1.0, 'No': 0.0}},
        'scaling': None,
        'bias_position': 'start'
    }
    original_rows = [
        ['1','3','1'],
        ['1', '1.5', '0'],
        ['1', '2.0', '0']
    ]
    rows = [
        [1,3,1],
        [1,1.5,0],
        [1,2.0,0]
        ]
    #  Assuming it has already been preprocessed
    preds = predict(rows, weights)
    print('Predictions:', preds)

