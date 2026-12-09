"""Load raw observations, preserve flags and split unobserved gaps."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

FIT_FILES = ('datatest.txt', 'datatraining.txt')
TEST_FILE = 'datatest2.txt'
VOLUME = 5.85 * 3.50 * 3.53

@dataclass
class Segment:
    name: str
    frame: pd.DataFrame
    @property
    def y(self): return self.frame.CO2.to_numpy(float)
    @property
    def o(self): return self.frame.Occupancy.to_numpy(float)
    @property
    def t(self): return (self.frame.date-self.frame.date.iloc[0]).dt.total_seconds().to_numpy()/3600
    @property
    def dt(self): return np.diff(self.t)
    @property
    def day(self): return self.frame.date.dt.strftime('%Y-%m-%d').to_numpy()
    @property
    def good(self): return self.frame.usable.to_numpy(bool)
    @property
    def scale(self): return self.frame.noise_scale.to_numpy(float)


def read_frame(path):
    df = pd.read_csv(path)
    required = {'date','CO2','Occupancy'}
    if not required.issubset(df): raise ValueError(f'{path}: required columns {required}')
    df = df.loc[:, ~df.columns.str.startswith('Unnamed:')].copy()
    df['date'] = pd.to_datetime(df.date, format='mixed', errors='raise')
    if df.date.isna().any() or df.date.duplicated().any(): raise ValueError(f'{path}: missing/duplicate timestamps')
    df = df.sort_values('date').reset_index(drop=True)
    for col in ['CO2','Occupancy']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    if not df.Occupancy.isin([0,1]).all(): raise ValueError('Occupancy must be binary and complete')
    if (df.CO2.dropna() < 0).any() or np.isinf(df.CO2).any(): raise ValueError('Invalid CO2')
    return df


def qc_flags(df, volume, allowance=40., lam_max=5., cout=440., gap=10):
    """Heuristic screening, not a validated fault classifier. Uses future neighbours for historical data only.
    Require an empty, dark event, no simultaneous humidity-ratio jump, and return near starting level.
    Keep occupied/local-plume events and log ambiguous ones. No automatic removal without cross-sensors.
    """
    y = df.CO2.to_numpy(float); o = df.Occupancy.to_numpy(float)
    dt = df.date.diff().dt.total_seconds().to_numpy()[1:]/3600
    dy = np.diff(y)
    gmax = 2500 * VOLUME / volume
    rise = allowance + gmax*o[:-1]*dt
    fall = allowance + lam_max*np.maximum(y[:-1]-cout,0)*dt
    ks = np.flatnonzero((dy>rise)|(-dy>fall))
    groups=[]
    for k in ks:
        if not groups or k-groups[-1][-1]>gap: groups.append([int(k)])
        else: groups[-1].append(int(k))
    has_cross = {'HumidityRatio','Light'}.issubset(df)
    dh = np.abs(np.diff(pd.to_numeric(df.HumidityRatio,errors='coerce').to_numpy(float))) if has_cross else None
    hcut = np.nanquantile(dh,.99) if has_cross and np.isfinite(dh).any() else np.nan
    flagged=np.zeros(len(df),bool); events=[]
    for group in groups:
        a,b=group[0],group[-1]
        event=df.iloc[a:b+2]
        empty=bool((event.Occupancy==0).all())
        light=pd.to_numeric(event.Light,errors='coerce').to_numpy(float) if has_cross else np.array([np.nan])
        dark=has_cross and np.isfinite(light).all() and bool(np.max(light)<=10.)
        hum=bool(np.nanmax(dh[a:b+1])>hcut) if has_cross and np.isfinite(hcut) and np.isfinite(dh[a:b+1]).all() else None
        returned=bool(abs(y[b+1]-y[a])<=2*allowance)
        mark=bool(b>a and empty and dark and hum is False and returned)
        if mark: flagged[a+1:b+1]=True
        events.append(dict(start=str(df.date.iloc[a+1]), end=str(df.date.iloc[b+1]),
                           empty=empty,dark=dark,humidity_jump=hum,returned=returned,
                           max_abs_jump=float(np.nanmax(np.abs(dy[a:b+1]))),
                           flagged=int(b-a) if mark else 0))
    return flagged,events


def load_segments(paths, volume=VOLUME, keep_suspects=False, range_multiplier=1.,
                  historical=True, gap_seconds=90., allowance=40., before=None, since=None):
    if volume<=0 or range_multiplier<1 or gap_seconds<=0 or allowance<=0: raise ValueError('Invalid settings')
    segments=[]; event_rows=[]
    for path in map(Path,paths):
        df=read_frame(path)
        if before is not None: df=df.loc[df.date<pd.Timestamp(before)].reset_index(drop=True)
        if since is not None: df=df.loc[df.date>=pd.Timestamp(since)].reset_index(drop=True)
        if not len(df) and (before is not None or since is not None): continue
        if len(df)<2: raise ValueError(f'{path}: need at least two rows')
        group=df.date.diff().dt.total_seconds().gt(gap_seconds).cumsum()
        for j,part in df.groupby(group,sort=False):
            part=part.copy().reset_index(drop=True)
            if len(part)<2: raise ValueError(f'{path}: isolated reading after gap; inspect data')
            flags,events=qc_flags(part,volume,allowance=allowance) if historical else (np.zeros(len(part),bool),[])
            part['suspect']=flags
            part['above_range']=part.CO2>2000
            part['usable']=part.CO2.notna() & (~flags | keep_suspects)
            # Sensitivity only: data-dependent weights are a working likelihood, not a calibrated sensor law.
            part['noise_scale']=np.where(part.above_range,range_multiplier,1.) if historical else 1.
            segments.append(Segment(f'{path.name}:{j}',part))
            event_rows.extend(dict(file=path.name,**e) for e in events)
    return segments,pd.DataFrame(event_rows,columns=['file','start','end','empty','dark','humidity_jump','returned','max_abs_jump','flagged'])


def slice_segments(segments, cutoff):
    """Chronological split, no transition across cutoff. For training-only validation."""
    cutoff=pd.Timestamp(cutoff); left=[]; right=[]
    for s in segments:
        for target,mask in [(left,s.frame.date<cutoff),(right,s.frame.date>=cutoff)]:
            df=s.frame.loc[mask].reset_index(drop=True).copy()
            if len(df)>1: target.append(Segment(s.name,df))
    if not left or not right: raise ValueError('Validation split must leave data on both sides')
    return left,right
