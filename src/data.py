"""Carga, auditoría y separación de materiales sin cruces entre conjuntos."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'critical_temp'
SEED = 42
CLASSES = ['baja (<10 K)', 'media (10–<77 K)', 'alta (≥77 K)']


def temperature_class(y):
    """10 K es un corte operativo; 77 K aproxima el punto de ebullición del N₂."""
    return np.digitize(np.asarray(y), [10, 77])


def load_data(root=ROOT):
    raw = pd.read_csv(root / 'data/raw/train.csv')
    chem = pd.read_csv(root / 'data/raw/unique_m.csv')
    if len(raw) != len(chem) or not np.allclose(raw[TARGET], chem[TARGET], rtol=0, atol=0):
        raise ValueError('No coincide la alineación de temperaturas entre archivos.')
    X = raw.drop(columns=TARGET)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError('Se encontraron valores no finitos; revisar antes de modelar.')
    amounts = chem.drop(columns=[TARGET, 'material']).to_numpy(float)
    if (amounts < 0).any() or (amounts.sum(1) <= 0).any():
        raise ValueError('Composición inválida.')
    # Unir por composición relativa o descriptores idénticos; las relaciones son transitivas.
    comp = pd.DataFrame(np.round(amounts / amounts.sum(1, keepdims=True), 10))
    keys = [pd.util.hash_pandas_object(v, index=False).to_numpy() for v in (comp, X)]
    parent = list(range(len(raw)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for key in keys:
        seen = {}
        for i, value in enumerate(key):
            if value in seen:
                parent[find(i)] = find(seen[value])
            else:
                seen[value] = i
    groups = np.array([find(i) for i in range(len(raw))])
    # Solo eliminar repeticiones exactas de descriptores, Tc y grupo.
    keep = ~raw.assign(group=groups).duplicated()
    df = raw.loc[keep].reset_index(drop=True)
    groups = groups[keep]
    ids = np.flatnonzero(keep)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(df, groups=groups))
    assert not set(groups[tr]) & set(groups[te])
    audit = {'original_rows':len(raw), 'predictors':X.shape[1], 'missing':int(raw.isna().sum().sum()),
             'exact_duplicates_removed':int((~keep).sum()), 'rows':len(df), 'groups':len(set(groups)),
             'train_rows':len(tr), 'test_rows':len(te), 'train_groups':len(set(groups[tr])), 'test_groups':len(set(groups[te]))}
    return df, groups, ids, tr, te, audit
