def load_csv(filepath, delimiter=',', skip_header=False):
    """
    Read CSV file and return rows as list of lists of strings.
    Parsing is done with str.split(delimiter). Empty lines are skipped.
    Quoted fields are NOT specially handled.

    Args:
        filepath (str): path to CSV file
        delimiter (str): delimiter character (default ',')
        skip_header (bool): if True, skip the first non-empty line

    Returns:
        rows (list of list of str)
    """
    rows = []
    first_nonempty_seen = False
    with open(filepath, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == '':
                continue
            if skip_header and not first_nonempty_seen:
                first_nonempty_seen = True
                continue
            first_nonempty_seen = True
            # manual split and strip fields
            fields = [field.strip() for field in line.split(delimiter)]
            rows.append(fields)
    return rows


def _try_convert(value):
    """
    Try to convert a string value to int, then float.
    If value is empty string, return None.
    Otherwise return converted value or original string.
    """
    if value == '':
        return None
    # try int
    try:
        ival = int(value)
        return ival
    except Exception:
        pass
    # try float
    try:
        fval = float(value)
        return fval
    except Exception:
        pass
    return value


def convert_column_types(rows, type_map=None):
    """
    Convert values in rows according to type_map or auto-detect.

    Args:
        rows (list of list of str): input rows (strings)
        type_map (list or None): if provided, a list of callables (e.g. int, float, str)
                                 or None for auto-detect. If shorter than number of
                                 columns it is extended with None (auto).

    Returns:
        converted_rows (list of list): values converted
    """
    if not rows:
        return []

    # determine number of columns as the maximum row length to be robust
    ncols = 0
    for r in rows:
        if len(r) > ncols:
            ncols = len(r)

    # prepare type_map
    if type_map is None:
        type_map = [None] * ncols
    else:
        # make a copy and extend if needed
        tm = list(type_map)
        if len(tm) < ncols:
            tm.extend([None] * (ncols - len(tm)))
        type_map = tm

    converted = []
    for row in rows:
        new_row = []
        for c in range(ncols):
            raw = row[c] if c < len(row) else ''
            conv = type_map[c]
            if conv is None:
                # auto-convert
                val = _try_convert(raw)
            else:
                # use provided conversion callable; treat empty as None where appropriate
                try:
                    if raw == '':
                        val = None
                    else:
                        val = conv(raw)
                except Exception:
                    # if conversion fails, keep original string
                    val = raw
            new_row.append(val)
        converted.append(new_row)
    return converted


def split_dataset(rows, train_frac=0.7, val_frac=0.15, test_frac=0.15):
    """
    Split rows into train/val/test using manual indexing. No shuffling done here.

    Args:
        rows (list): dataset rows (any type)
        train_frac (float): fraction for training set
        val_frac (float): fraction for validation set
        test_frac (float): fraction for test set

    Returns:
        (train_rows, val_rows, test_rows)
    """
    if not rows:
        return [], [], []

    n = len(rows)
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-9:
        # normalize fractions so they sum to 1
        train_frac = train_frac / total
        val_frac = val_frac / total
        test_frac = test_frac / total

    # compute manual indices
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train = []
    val = []
    test = []

    # manual indexing to fill splits
    i = 0
    while i < n:
        if i < train_end:
            train.append(rows[i])
        elif i < val_end:
            val.append(rows[i])
        else:
            test.append(rows[i])
        i += 1

    return train, val, test


def split_X_y(rows, label_index=-1):
    """
    Given rows (list of lists), separate features X and labels y.
    label_index: index of column to treat as label (default -1 => last column)

    Returns:
        X (list of lists), y (list)
    """
    if not rows:
        return [], []
    X = []
    y = []
    for row in rows:
        # handle short rows gracefully
        length = len(row)
        idx = label_index if label_index >= 0 else length + label_index
        if idx < 0 or idx >= length:
            # no label in this row; treat whole row as X and label as None
            X.append(list(row))
            y.append(None)
        else:
            # features: all columns except label_index
            features = [row[j] for j in range(length) if j != idx]
            X.append(features)
            y.append(row[idx])
    return X, y


if __name__ == '__main__':
    
    print("data_loader.py: provides load_csv, convert_column_types, split_dataset, split_X_y")
    
    rows = load_csv('Student_Performance.csv', delimiter=',', skip_header=True)
    converted = convert_column_types(rows)
    train, val, test = split_dataset(converted)
    print(len(rows), len(train), len(val), len(test))
    print(rows[0:5])
    print(converted[0:5])

