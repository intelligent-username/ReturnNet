"""Pandas-based data loader."""


from gluonts.dataset.pandas import PandasDataset

from .common import load_parquet_as_dataframe
from .config import ASSET_CONFIG
from .gluonts import _regularize_time_index


def load_pandas_dataset(
    asset_type: str,
    prediction_length: int = 24,
) -> PandasDataset:
    """
    Load data as a GluonTS PandasDataset.
    
    This is an alternative to ListDataset that works directly with pandas.
    
    :param asset_type: Asset type to load
    :param prediction_length: Forecast horizon
    
    Returns a PandasDataset
    """
    config = ASSET_CONFIG.get(asset_type)
    if config is None:
        raise ValueError(f"Unknown asset type: {asset_type}")
    
    freq = config["freq"]
    target_col = config["target_col"]
    item_id_col = config.get("item_id_col")
    
    df = load_parquet_as_dataframe(asset_type)
    
    # PandasDataset expects:
    # - DataFrame with DatetimeIndex
    # - target column specified
    # - optionally item_id for multiple series
    
    if item_id_col and item_id_col in df.columns:
        series = {
            item_id: _regularize_time_index(group[[target_col]], freq)
            for item_id, group in df.groupby(item_id_col)
        }
    else:
        series = {None: _regularize_time_index(df[[target_col]], freq)}

    series = {
        item_id: frame for item_id, frame in series.items()
        if not frame.empty and frame[target_col].notna().any()
    }
    if not series:
        raise ValueError("No observed targets available for PandasDataset")
    return PandasDataset(series, target=target_col, freq=freq)
