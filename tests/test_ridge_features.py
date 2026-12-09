from pathlib import Path
import numpy as np
import pandas as pd
from sensor_forecast_audit import features
from src.data import read_frame


def test_target_independence_and_causal_history():
    path=Path(__file__).resolve().parents[1]/'data'/'datatest2.txt'
    d=read_frame(path); original=features(d)
    assert original.shape==(9752,48)
    altered=d.copy(); altered['CO2']=np.arange(len(d))*100.
    pd.testing.assert_frame_equal(original,features(altered))
    altered=d.copy(); cols=['Temperature','Humidity','HumidityRatio','Light','Occupancy']
    altered.loc[500:,cols]=0
    pd.testing.assert_frame_equal(original.iloc[:500],features(altered).iloc[:500])
