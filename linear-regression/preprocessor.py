def encode_categorical(rows, categorical_indices,
                       mappings=None,
                       unknown_value=0.0):
    """Encode categorical columns using explicit if-statements and loops.

    Parameters
    ----------
    rows: list of rows (each row is a list of values)
    categorical_indices: list of column indices to encode
    mappings: optional dict {col_idx: {category_str: numeric_code}} to reuse/seed mapping
    unknown_value: value used if a cell is empty or cannot be interpreted

    Returns
    -------
    new_rows: list of rows with specified columns converted to floats
    mappings_out: mapping dict created/updated for these columns (useful for test/val sets)

    Notes
    -----
    - Uses explicit if checks for common binary/categorical formats like 'Yes'/'No', 'Y'/'N',
      'True'/'False', 'Male'/'Female'. For other strings, assigns incremental integers 0,1,2...
    - All outputs for encoded columns are floats (e.g., 0.0, 1.0)
    """
    if mappings is None:
        mappings = {}

    # Ensure we have a dict for each categorical index
    maps_out = {}
    counters = {}
    for ci in categorical_indices:
        if ci in mappings and isinstance(mappings[ci], dict):
            # copy provided mapping
            maps_out[ci] = dict(mappings[ci])
            # set counter to next integer not used
            max_assigned = -1
            for v in maps_out[ci].values():
                try:
                    iv = int(v)
                    if iv > max_assigned:
                        max_assigned = iv
                except Exception:
                    # ignore
                    pass
            counters[ci] = max_assigned + 1
        else:
            maps_out[ci] = {}
            counters[ci] = 0

    new_rows = []

    for row in rows:
        # defensive: if row shorter than index, skip that column
        new_row = row[:]  # shallow copy
        for ci in categorical_indices:
            if ci >= len(row):
                # missing column in this row
                # ensure row is long enough by extending with unknown_value
                while len(new_row) <= ci:
                    new_row.append(float(unknown_value))
                new_row[ci] = float(unknown_value)
                continue

            val = row[ci]
            code = None

            # Explicit string-based checks
            if isinstance(val, str):
                v = val.strip()
                lower = v.lower()
                if v == '':
                    code = float(unknown_value)
                elif lower in ('yes', 'y', 'true', 't', '1'):
                    code = 1.0
                elif lower in ('no', 'n', 'false', 'f', '0'):
                    code = 0.0
                elif lower in ('male', 'm'):
                    code = 1.0
                elif lower in ('female', 'f'):
                    code = 0.0
                else:
                    # Try to see if string contains a numeric-looking token
                    stripped = v.replace(',', '')
                    try:
                        nf = float(stripped)
                        code = float(nf)
                    except Exception:
                        # use mapping dict: if exists use it, otherwise assign new integer code
                        if v in maps_out[ci]:
                            code = float(maps_out[ci][v])
                        else:
                            code = float(counters[ci])
                            maps_out[ci][v] = int(counters[ci])
                            counters[ci] += 1
            else:
                # Non-string: try converting to float (already numeric)
                try:
                    code = float(val)
                except Exception:
                    code = float(unknown_value)

            new_row[ci] = float(code)
        new_rows.append(new_row)

    return new_rows, maps_out


def compute_min_max(rows, feature_indices):
    """Compute min and max for specified feature indices using loops.

    Returns two dicts: mins and maxs keyed by feature index.
    Non-numeric cells are ignored. If no numeric values exist for a feature,
    min and max are set to 0.0.
    """
    mins = {}
    maxs = {}

    for ci in feature_indices:
        found_any = False
        minv = 0.0
        maxv = 0.0
        for r in rows:
            if ci >= len(r):
                continue
            try:
                v = float(r[ci])
            except Exception:
                continue
            if not found_any:
                minv = v
                maxv = v
                found_any = True
            else:
                if v < minv:
                    minv = v
                if v > maxv:
                    maxv = v
        if not found_any:
            mins[ci] = 0.0
            maxs[ci] = 0.0
        else:
            mins[ci] = float(minv)
            maxs[ci] = float(maxv)
    return mins, maxs


def compute_mean_std(rows, feature_indices):
    """Compute mean and sample standard deviation for each feature index using loops.

    Uses Bessel's correction (n-1) for sample std when count>1. If count<=1,
    std is set to 0.0 to avoid division by zero.
    """
    means = {}
    stds = {}

    for ci in feature_indices:
        s = 0.0
        cnt = 0
        for r in rows:
            if ci >= len(r):
                continue
            try:
                v = float(r[ci])
            except Exception:
                continue
            s += v
            cnt += 1
        if cnt == 0:
            means[ci] = 0.0
            stds[ci] = 0.0
            continue
        mean = s / cnt
        # compute sum squared deviations
        ss = 0.0
        for r in rows:
            if ci >= len(r):
                continue
            try:
                v = float(r[ci])
            except Exception:
                continue
            diff = v - mean
            ss += diff * diff
        if cnt > 1:
            var = ss / (cnt - 1)
            std = var ** 0.5
        else:
            std = 0.0
        means[ci] = float(mean)
        stds[ci] = float(std)
    return means, stds


def min_max_scale(rows, feature_indices, feature_range=(0.0, 1.0)):
    """Apply min-max scaling to specified feature columns using loops.

    Maps each value x to a + (x - min)/(max - min) * (b - a).
    If max==min for a feature, maps all its values to midpoint of target range.
    Non-numeric values are mapped to the lower end of the target range.

    Returns a new list of rows (does not modify input).
    """
    a, b = feature_range
    mins, maxs = compute_min_max(rows, feature_indices)

    new_rows = []
    for r in rows:
        nr = r[:]  # copy
        for ci in feature_indices:
            if ci >= len(r):
                # extend row if needed
                while len(nr) <= ci:
                    nr.append(float(a))
                continue
            try:
                v = float(r[ci])
            except Exception:
                nr[ci] = float(a)
                continue
            minv = mins.get(ci, 0.0)
            maxv = maxs.get(ci, 0.0)
            if maxv == minv:
                nr[ci] = float((a + b) / 2.0)
            else:
                scaled = a + ((v - minv) * (b - a)) / (maxv - minv)
                nr[ci] = float(scaled)
        new_rows.append(nr)
    return new_rows


def z_score_scale(rows, feature_indices):
    """Apply z-score scaling (standardization) using loops.

    For each feature: (x - mean) / std. If std==0, maps values to 0.0.
    Non-numeric values mapped to 0.0.
    """
    means, stds = compute_mean_std(rows, feature_indices)

    new_rows = []
    for r in rows:
        nr = r[:]
        for ci in feature_indices:
            if ci >= len(r):
                while len(nr) <= ci:
                    nr.append(0.0)
                continue
            try:
                v = float(r[ci])
            except Exception:
                nr[ci] = 0.0
                continue
            mean = means.get(ci, 0.0)
            std = stds.get(ci, 0.0)
            if std == 0.0:
                nr[ci] = 0.0
            else:
                nr[ci] = float((v - mean) / std)
        new_rows.append(nr)
    return new_rows


def add_bias_column(rows, position='start'):
    """Insert a bias column (ones) at the start or end of each row.

    position: 'start' or 'end'
    Returns new list of rows (does not modify input).
    """
    new_rows = []
    for r in rows:
        if position == 'start':
            nr = [1.0] + r[:]
        else:
            nr = r[:] + [1.0]
        new_rows.append(nr)
    return new_rows


def infer_numeric_feature_indices(rows):
    """Infer indices that are numeric for the first row sample.

    This is a simple helper — it checks the first row and returns indices where
    casting to float succeeds. Use cautiously if dataset has missing values.
    """
    if not rows:
        return []
    indices = []
    first = rows[0]
    for i, v in enumerate(first):
        try:
            _ = float(v)
            indices.append(i)
        except Exception:
            # skip
            pass
    return indices

def preprocess_sample(sample_rows, encoded_training_rows, total_numeric_indices, scaling='minmax', single_feature=True):
    """Preprocess sample data using training set statistics. Returns scaled sample with bias and rescaling params."""
    
    # Encode categorical columns in sample
    feature_indices_all_sample = list(range(len(sample_rows[0]))) if sample_rows and sample_rows[0] else []
    numeric_indices_sample = infer_numeric_feature_indices(sample_rows)
    categorical_indices_sample = [i for i in feature_indices_all_sample if i not in numeric_indices_sample]
    
    encoded_rows_sample, _ = encode_categorical(sample_rows, categorical_indices_sample, mappings=None, unknown_value=1000)
    print("Encoded rows Sample:", encoded_rows_sample[0:1])
    # print("Total numeric feature indices:", total_numeric_indices)
    
    if scaling == 'minmax':
        mins, maxs = compute_min_max(encoded_training_rows, total_numeric_indices)
        target_min = mins[5]
        target_max = maxs[5]
        # print("Target min:", target_min, "Target max:", target_max)
        
        if single_feature:
            feature_idx = 1
            feature_min = mins[feature_idx]
            feature_max = maxs[feature_idx]
            scaled_sample = []
            for row in encoded_rows_sample:
                val = float(row[0])
                scaled_val = 0.5 if feature_max == feature_min else (val - feature_min) / (feature_max - feature_min)
                scaled_sample.append([scaled_val])
        else:
            feature_mins = {k: mins[k] for k in range(5)}
            feature_maxs = {k: maxs[k] for k in range(5)}
            scaled_sample = []
            for row in encoded_rows_sample:
                scaled_row = []
                for i in range(len(row)):
                    val = float(row[i])
                    if i in feature_mins and i in feature_maxs:
                        minv = feature_mins[i]
                        maxv = feature_maxs[i]
                        scaled_row.append(0.5 if maxv == minv else (val - minv) / (maxv - minv))
                    else:
                        scaled_row.append(val)
                scaled_sample.append(scaled_row)
        
        print("MinMax Scaled Sample:", scaled_sample)
        x_standardized_sample = add_bias_column(scaled_sample, position='start')
        # print("Sample with bias:", x_standardized_sample)
        return x_standardized_sample, target_min, target_max
    
    elif scaling == 'zscore':
        means, stds = compute_mean_std(encoded_training_rows, total_numeric_indices)
        target_mean = means[5]
        target_std = stds[5]
        # print("Target mean:", target_mean, "Target std:", target_std)
        
        if single_feature:
            feature_idx = 1
            feature_mean = means[feature_idx]
            feature_std = stds[feature_idx]
            scaled_sample = []
            for row in encoded_rows_sample:
                val = float(row[0])
                scaled_val = 0.0 if feature_std == 0.0 else (val - feature_mean) / feature_std
                scaled_sample.append([scaled_val])
        else:
            feature_means = {k: means[k] for k in range(5)}
            feature_stds = {k: stds[k] for k in range(5)}
            scaled_sample = []
            for row in encoded_rows_sample:
                scaled_row = []
                for i in range(len(row)):
                    val = float(row[i])
                    if i in feature_means and i in feature_stds:
                        mean = feature_means[i]
                        std = feature_stds[i]
                        scaled_row.append(0.0 if std == 0.0 else (val - mean) / std)
                    else:
                        scaled_row.append(val)
                scaled_sample.append(scaled_row)
        
        print("Z-Score Scaled Sample:", scaled_sample)
        x_standardized_sample = add_bias_column(scaled_sample, position='start')
        # print("Sample with bias:", x_standardized_sample)
        return x_standardized_sample, target_mean, target_std

def preprocess_pipeline(rows, scaling='minmax'):
    """Single function to encode and scale data."""
    numeric_indices = infer_numeric_feature_indices(rows)
    categorical_indices = [i for i in range(len(rows[0])) if i not in numeric_indices]
    encoded_rows, cat_maps = encode_categorical(rows, categorical_indices, mappings=None, unknown_value=1000)
    total_numeric_indices = infer_numeric_feature_indices(encoded_rows)
    
    if scaling == 'minmax':
        scaled = min_max_scale(encoded_rows, total_numeric_indices)
    elif scaling == 'zscore':
        scaled = z_score_scale(encoded_rows, total_numeric_indices)
    else:
        raise ValueError("Invalid scaling type")
    
    return add_bias_column(scaled, position='start'), cat_maps, encoded_rows, total_numeric_indices


def correlation(x, y):
    """Compute Pearson correlation coefficient between x and y."""
    n = len(x)
    mean_x = sum(x)/n
    mean_y = sum(y)/n
    num = 0.0
    sx = 0.0
    sy = 0.0
    for i in range(n):
        dx = x[i] - mean_x
        dy = y[i] - mean_y
        num += dx*dy
        sx += dx*dx
        sy += dy*dy
    denom = (sx**0.5) * (sy**0.5)
    if denom == 0.0:
        return 0.0
    return num/denom


def analyze_feature_correlations(X_train, y_train, feature_names=None):
    """Compute correlation of each feature with target and report results."""
    if not X_train or not y_train:
        print("No data to analyze")
        return
    
    n_features = len(X_train[0]) if X_train else 0
    
    if feature_names is None:
        feature_names = ['feature_{}'.format(i) for i in range(n_features)]
    
    print("\n=== FEATURE CORRELATION ANALYSIS ===")
    print("Correlation of each feature with target (higher = stronger linear relationship):\n")
    
    correlations_list = []
    for j in range(n_features):
        x_col = [r[j] for r in X_train]
        corr = correlation(x_col, y_train)
        correlations_list.append((feature_names[j], corr, j))
    # Sort by absolute correlation
    correlations_list.sort(key=lambda t: abs(t[1]), reverse=True)
    print("Ranked by strength (absolute correlation):")
    for i, (name, corr, idx) in enumerate(correlations_list):
        print("  {}. {} (index {}) -> {:.6f}".format(i+1, name, idx, corr))
    
    print("="*40 + "\n")
    
    return correlations_list





if __name__ == '__main__':
    # quick self-check (not exhaustive)
    sample = [
        ['Alice', 'Yes', '23', '5.6'],
        ['Bob', 'No', '30', '6.0'],
        ['Carol', 'Y', '70', '5.4']
    ]
    indices = infer_numeric_feature_indices(sample)
    print('Indices:', indices)
    encoded, maps = encode_categorical(sample, [1],mappings=None,unknown_value=1000)
    print('Encoded:', encoded)
    print('Maps:', maps)
    mins, maxs = compute_min_max(encoded, indices)
    print('mins:', mins, 'maxs:', maxs)
    mean, std = compute_mean_std(encoded, indices)
    print('mean:' , mean, 'std:', std)
    std_scaled = z_score_scale(encoded, indices)
    print('std_scaled', std_scaled)



    scaled = min_max_scale(encoded, indices)
    print('Scaled:', scaled)
    with_bias = add_bias_column(scaled, position='start')
    print('With bias:', with_bias)

