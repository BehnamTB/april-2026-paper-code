# %% [markdown]
# # Camp Fire evacuation timing: discrete-time cloglog / logit notebook
# 
# This notebook builds a **discrete-time event-history model** for the 672 individuals
# with identified evacuation times. The interpretation is:
# 
# > among observed evacuees, what factors are associated with **earlier vs later**
# > evacuation onset on November 8, 2018?
# 
# Main design choices in this notebook:
# - risk window starts at **7:00 AM**
# - time interval is **15 minutes**
# - main model is **cloglog**
# - robustness model is **logit**
# - own fire exposure is distance to the nearest fire spot observed **up to interval start**
# - warning is a binary dynamic variable
# - order is represented by an **order stage** (0 to 4)
# - peer variables are constructed from the **final combined network**
# - static network features are computed from the same final network
# 
# Notes:
# - This notebook does **not** model non-evacuees because exact evacuation timing is only
#   available for 672 people.
# - The final combined network file is assumed to be provided later.
# - If a full all-users table is available, the notebook can use it for richer peer summaries.

# %%
# Cell 1 — configuration
from pathlib import Path

# ---------------------------
# File paths
# ---------------------------
DATA_DIR = Path('/mnt/data')
PERSON_PATH = DATA_DIR / 'df_forR_Jan2026_5.csv'
FIRE_PATH = DATA_DIR / 'firespots_nov8.csv'

# Provide this later when you have the final combined network.
# Expected columns at minimum: From, To, overlap_time, overlap_count
NETWORK_PATH = DATA_DIR / 'final_combined_network.csv'   # <-- change when ready

# Optional full all-users file.
# If provided, it should contain at least: maid, x_f, y_f, warning, order_1..order_4
ALL_USERS_PATH = None   # e.g., DATA_DIR / 'all_users_home_bg_info.csv'

# ---------------------------
# Time setup
# ---------------------------
START_HOUR = 7.0                 # 7:00 AM
INTERVAL_MIN = 15
STEP_HR = INTERVAL_MIN / 60.0    # 0.25 hour

# ---------------------------
# Modeling options
# ---------------------------
USE_WEIGHTED_PEERS = False       # main model = unweighted, robustness can set True
WEIGHT_COL = 'overlap_time'      # alternative: 'overlap_count'

# Approximate betweenness on large graph can be expensive.
COMPUTE_APPROX_BETWEENNESS = False
BETWEENNESS_K = 200              # increase if you want a more stable approximation

# Peer evacuation variable uses only neighbors with known evtime.
INCLUDE_PEER_EVACUATION = True

# Continuous covariates to consider for scaling later.
BG_STATIC_CANDIDATES = [
    'Median_Household_Income',
    'Perc_65plus',
    'Perc_Under5',
    'Perc_RenterOccupied_Among_Occupied',
    'Perc_MobileHomes',
    'Perc_LimitedEnglish_HH',
]

# %%
# Cell 2 — imports
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import networkx as nx
import statsmodels.api as sm
import statsmodels.formula.api as smf

pd.set_option('display.max_columns', 200)
pd.set_option('display.width', 200)

# %%
# Cell 3 — helper functions

def zscore(series: pd.Series) -> pd.Series:
    """Safe z-score that leaves constant/all-null series unchanged."""
    s = pd.to_numeric(series, errors='coerce')
    sd = s.std(skipna=True)
    if pd.isna(sd) or sd == 0:
        return s - s.mean(skipna=True)
    return (s - s.mean(skipna=True)) / sd


def to_hour_decimal(value):
    """
    Convert fire TimeH or other hour-like values to float hour-decimal.
    Expected to already be numeric in your current files.
    """
    return pd.to_numeric(value, errors='coerce')


def build_person_period(df_person: pd.DataFrame, start_hour: float, step_hr: float) -> pd.DataFrame:
    """
    Expand one row per person into person-interval rows until the interval containing evtime.
    Output rows include interval start/end, interval index, and event indicator.
    """
    rows = []
    for r in df_person.itertuples(index=False):
        evtime = float(r.evtime)
        if np.isnan(evtime) or evtime < start_hour:
            continue
        event_idx = int(np.floor((evtime - start_hour) / step_hr))
        for t_idx in range(event_idx + 1):
            t_start = start_hour + t_idx * step_hr
            t_end = t_start + step_hr
            rows.append({
                'maid': r.maid,
                't_idx': t_idx,
                't_start': t_start,
                't_end': t_end,
                'time_since_start_hr': t_start - start_hour,
                'event': int(t_idx == event_idx),
            })
    long_df = pd.DataFrame(rows)
    return long_df


def compute_cumulative_fire_distance(home_df: pd.DataFrame,
                                     fire_df: pd.DataFrame,
                                     interval_starts: np.ndarray,
                                     x_col: str = 'x_f',
                                     y_col: str = 'y_f') -> pd.DataFrame:
    """
    For each interval start t, compute nearest distance from each home to any fire spot with TimeH <= t.
    Returns a long table: maid, t_start, own_fire_dist_it.
    """
    homes = home_df[['maid', x_col, y_col]].drop_duplicates().copy()
    home_xy = homes[[x_col, y_col]].to_numpy()
    out = []

    fire_df = fire_df.dropna(subset=['TimeH', 'X', 'Y']).copy()
    fire_df = fire_df.sort_values('TimeH')

    for t in interval_starts:
        active = fire_df.loc[fire_df['TimeH'] <= t, ['X', 'Y']]
        if active.empty:
            dist = np.full(len(homes), np.nan)
        else:
            tree = cKDTree(active.to_numpy())
            dist, _ = tree.query(home_xy, k=1)
        tmp = pd.DataFrame({
            'maid': homes['maid'].values,
            't_start': t,
            'own_fire_dist_it': dist,
        })
        out.append(tmp)

    return pd.concat(out, ignore_index=True)


def add_warning_and_order_stage(long_df: pd.DataFrame, person_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-varying warning and order stage variables from person-level timing columns.
    warning_received_it = 1 if warning <= t_start
    order_stage_it = count of non-null order_k with order_k <= t_start
    any_order_it = 1 if order_stage_it >= 1
    """
    order_cols = ['order_1', 'order_2', 'order_3', 'order_4']
    base = person_df[['maid', 'warning'] + order_cols].copy()
    merged = long_df.merge(base, on='maid', how='left')

    merged['warning_received_it'] = np.where(
        merged['warning'].notna() & (merged['warning'] <= merged['t_start']), 1, 0
    )

    stage = np.zeros(len(merged), dtype=int)
    for col in order_cols:
        stage += np.where(merged[col].notna() & (merged[col] <= merged['t_start']), 1, 0)
    merged['order_stage_it'] = stage
    merged['any_order_it'] = (merged['order_stage_it'] >= 1).astype(int)
    return merged


def normalize_edge_columns(df_edges: pd.DataFrame) -> pd.DataFrame:
    """Standardize edge column names to source, target, overlap_time, overlap_count."""
    rename_map = {}
    if 'From' in df_edges.columns:
        rename_map['From'] = 'source'
    if 'To' in df_edges.columns:
        rename_map['To'] = 'target'
    out = df_edges.rename(columns=rename_map).copy()
    required = ['source', 'target']
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f'Network file is missing required columns: {missing}')
    if 'overlap_time' not in out.columns:
        out['overlap_time'] = 1.0
    if 'overlap_count' not in out.columns:
        out['overlap_count'] = 1.0
    return out


def build_directed_ego_edges(df_edges: pd.DataFrame, ego_ids: set) -> pd.DataFrame:
    """
    Convert undirected edges to directed ego->alter edges, keeping only rows where ego is in ego_ids.
    """
    a = df_edges[['source', 'target', 'overlap_time', 'overlap_count']].copy()
    b = df_edges[['target', 'source', 'overlap_time', 'overlap_count']].copy()
    b.columns = ['source', 'target', 'overlap_time', 'overlap_count']
    directed = pd.concat([a, b], ignore_index=True)
    directed = directed[directed['source'].isin(ego_ids)].copy()
    directed = directed[directed['source'] != directed['target']].copy()
    return directed


def compute_static_network_features(df_edges: pd.DataFrame,
                                    ego_ids: set,
                                    compute_betweenness: bool = False,
                                    betweenness_k: int = 200) -> pd.DataFrame:
    """
    Compute static network / ego features.
    Main features are light-weight and scale better than exact global centrality.
    Optional approximate betweenness can be turned on later.
    """
    G = nx.Graph()
    for r in df_edges[['source', 'target', 'overlap_time', 'overlap_count']].itertuples(index=False):
        G.add_edge(r.source, r.target, overlap_time=float(r.overlap_time), overlap_count=float(r.overlap_count))

    degree_dict = dict(G.degree())
    strength_time = {n: 0.0 for n in G.nodes()}
    strength_count = {n: 0.0 for n in G.nodes()}
    for u, v, d in G.edges(data=True):
        strength_time[u] += d.get('overlap_time', 1.0)
        strength_time[v] += d.get('overlap_time', 1.0)
        strength_count[u] += d.get('overlap_count', 1.0)
        strength_count[v] += d.get('overlap_count', 1.0)

    ego_df = pd.DataFrame({'maid': list(ego_ids)})
    ego_df['ego_degree'] = ego_df['maid'].map(degree_dict).fillna(0).astype(float)
    ego_df['ego_strength_time'] = ego_df['maid'].map(strength_time).fillna(0.0)
    ego_df['ego_strength_count'] = ego_df['maid'].map(strength_count).fillna(0.0)
    ego_df['ego_avg_tie_time'] = np.where(
        ego_df['ego_degree'] > 0,
        ego_df['ego_strength_time'] / ego_df['ego_degree'],
        0.0,
    )
    ego_df['ego_avg_tie_count'] = np.where(
        ego_df['ego_degree'] > 0,
        ego_df['ego_strength_count'] / ego_df['ego_degree'],
        0.0,
    )

    if compute_betweenness:
        btw = nx.betweenness_centrality(G, k=min(betweenness_k, max(len(G) - 1, 1)), normalized=True, seed=42)
        ego_df['ego_betweenness_approx'] = ego_df['maid'].map(btw).fillna(0.0)
    else:
        ego_df['ego_betweenness_approx'] = 0.0

    return ego_df


def build_alter_time_table(alter_df: pd.DataFrame,
                           fire_df: pd.DataFrame,
                           interval_starts: np.ndarray) -> pd.DataFrame:
    """
    Create time-varying alter-level statuses for peer aggregation.
    Required columns in alter_df: maid, x_f, y_f, warning, order_1..order_4, evtime(optional)
    """
    alter_df = alter_df.copy()
    fire_long = compute_cumulative_fire_distance(alter_df, fire_df, interval_starts, x_col='x_f', y_col='y_f')

    order_cols = ['order_1', 'order_2', 'order_3', 'order_4']
    base = alter_df[['maid', 'warning'] + order_cols].copy()

    # Cross-join alters with interval starts
    t_df = pd.DataFrame({'t_start': interval_starts})
    alter_grid = alter_df[['maid']].drop_duplicates().merge(t_df, how='cross')
    alter_grid = alter_grid.merge(base, on='maid', how='left')
    alter_grid = alter_grid.merge(fire_long, on=['maid', 't_start'], how='left')

    alter_grid['neighbor_warning_it'] = np.where(
        alter_grid['warning'].notna() & (alter_grid['warning'] <= alter_grid['t_start']), 1, 0
    )

    stage = np.zeros(len(alter_grid), dtype=int)
    for col in order_cols:
        stage += np.where(alter_grid[col].notna() & (alter_grid[col] <= alter_grid['t_start']), 1, 0)
    alter_grid['neighbor_order_stage_it'] = stage
    alter_grid['neighbor_any_order_it'] = (alter_grid['neighbor_order_stage_it'] >= 1).astype(int)

    if 'evtime' in alter_df.columns:
        ev_base = alter_df[['maid', 'evtime']].copy()
        alter_grid = alter_grid.merge(ev_base, on='maid', how='left')
        alter_grid['neighbor_evacuated_before_it'] = np.where(
            alter_grid['evtime'].notna() & (alter_grid['evtime'] < alter_grid['t_start']), 1, 0
        )
        alter_grid['neighbor_has_known_evtime'] = alter_grid['evtime'].notna().astype(int)
    else:
        alter_grid['neighbor_evacuated_before_it'] = np.nan
        alter_grid['neighbor_has_known_evtime'] = 0

    return alter_grid


def aggregate_peer_features(directed_edges: pd.DataFrame,
                            alter_time_df: pd.DataFrame,
                            use_weighted: bool = False,
                            weight_col: str = 'overlap_time',
                            include_peer_evacuation: bool = True) -> pd.DataFrame:
    """
    Aggregate alter statuses to ego-time features.
    Returns one row per (maid, t_start).
    """
    edges = directed_edges.copy()
    if use_weighted:
        edges['w'] = edges[weight_col].astype(float)
        edges.loc[~np.isfinite(edges['w']) | (edges['w'] <= 0), 'w'] = 1.0
    else:
        edges['w'] = 1.0

    out_list = []
    for t, alter_slice in alter_time_df.groupby('t_start', sort=True):
        temp = edges.merge(
            alter_slice[['maid', 'neighbor_warning_it', 'neighbor_order_stage_it', 'neighbor_any_order_it',
                         'own_fire_dist_it', 'neighbor_evacuated_before_it', 'neighbor_has_known_evtime']],
            left_on='target', right_on='maid', how='left'
        )
        temp = temp.rename(columns={'own_fire_dist_it': 'neighbor_fire_dist_it'})

        # Weighted or unweighted peer summaries
        grp = temp.groupby('source', as_index=False)
        if use_weighted:
            agg = grp.apply(lambda g: pd.Series({
                'peer_warning_share_it': np.average(g['neighbor_warning_it'].fillna(0), weights=g['w']),
                'peer_order_stage_mean_it': np.average(g['neighbor_order_stage_it'].fillna(0), weights=g['w']),
                'peer_any_order_share_it': np.average(g['neighbor_any_order_it'].fillna(0), weights=g['w']),
                'peer_fire_dist_mean_it': np.average(g['neighbor_fire_dist_it'].fillna(np.nanmedian(g['neighbor_fire_dist_it'])), weights=g['w']) if g['neighbor_fire_dist_it'].notna().any() else np.nan,
                'peer_degree_count': len(g),
            })).reset_index(drop=True)
            agg['maid'] = grp['source'].first().values
        else:
            agg = grp.agg(
                peer_warning_share_it=('neighbor_warning_it', 'mean'),
                peer_order_stage_mean_it=('neighbor_order_stage_it', 'mean'),
                peer_any_order_share_it=('neighbor_any_order_it', 'mean'),
                peer_fire_dist_mean_it=('neighbor_fire_dist_it', 'mean'),
                peer_degree_count=('target', 'size'),
            ).rename(columns={'source': 'maid'}).reset_index()

        if include_peer_evacuation:
            known = temp[temp['neighbor_has_known_evtime'] == 1].copy()
            if not known.empty:
                if use_weighted:
                    evac_agg = known.groupby('source', as_index=False).apply(
                        lambda g: pd.Series({
                            'peer_evac_share_it': np.average(g['neighbor_evacuated_before_it'].fillna(0), weights=g['w']),
                            'peer_known_evtime_n': int(g['neighbor_has_known_evtime'].sum()),
                        })
                    ).reset_index(drop=True)
                    evac_agg['maid'] = known.groupby('source')['source'].first().values
                else:
                    evac_agg = known.groupby('source', as_index=False).agg(
                        peer_evac_share_it=('neighbor_evacuated_before_it', 'mean'),
                        peer_known_evtime_n=('neighbor_has_known_evtime', 'sum'),
                    )
                    evac_agg = evac_agg.rename(columns={'source': 'maid'})
                agg = agg.merge(evac_agg, on='maid', how='left')
            else:
                agg['peer_evac_share_it'] = np.nan
                agg['peer_known_evtime_n'] = 0

        agg['t_start'] = t
        out_list.append(agg)

    peer_df = pd.concat(out_list, ignore_index=True) if out_list else pd.DataFrame(columns=['maid', 't_start'])
    return peer_df


def fit_glm_with_cluster(df: pd.DataFrame, formula: str, link: str = 'cloglog'):
    """
    Fit a binomial GLM with cluster-robust SE by maid.
    link: 'cloglog' or 'logit'
    """
    if link == 'cloglog':
        fam = sm.families.Binomial(link=sm.families.links.cloglog())
    elif link == 'logit':
        fam = sm.families.Binomial(link=sm.families.links.logit())
    else:
        raise ValueError("link must be 'cloglog' or 'logit'")

    model = smf.glm(formula=formula, data=df, family=fam)
    res = model.fit(cov_type='cluster', cov_kwds={'groups': df['maid']})
    return res

# %%
# Cell 4 — load person-level and fire data
person = pd.read_csv(PERSON_PATH)
fire = pd.read_csv(FIRE_PATH)

# Basic time normalization
fire['TimeH'] = fire['TimeH'].apply(to_hour_decimal)

print('person shape:', person.shape)
print('fire shape:', fire.shape)
print('\nperson columns:\n', list(person.columns))
print('\nfire columns:\n', list(fire.columns))

# %%
# Cell 5 — basic cleaning and first look
# Keep the columns needed for the first-pass model.
keep_cols = [
    'maid', 'evtime', 'x_f', 'y_f', 'warning',
    'order_1', 'order_2', 'order_3', 'order_4',
] + BG_STATIC_CANDIDATES

missing_keep = [c for c in keep_cols if c not in person.columns]
if missing_keep:
    raise ValueError(f'Missing expected person columns: {missing_keep}')

person_model = person[keep_cols].copy()

# Enforce numeric types where relevant
num_cols = ['evtime', 'x_f', 'y_f', 'warning', 'order_1', 'order_2', 'order_3', 'order_4'] + BG_STATIC_CANDIDATES
for c in num_cols:
    person_model[c] = pd.to_numeric(person_model[c], errors='coerce')

# Keep only rows with valid event time and home coordinates
person_model = person_model.dropna(subset=['maid', 'evtime', 'x_f', 'y_f']).copy()
person_model = person_model[person_model['evtime'] >= START_HOUR].copy()

print('person_model shape after cleaning:', person_model.shape)
print(person_model[['evtime', 'warning', 'order_1', 'order_2', 'order_3', 'order_4']].describe())

# %%
# Cell 6 — optional: load final network and optional all-users file
if NETWORK_PATH.exists():
    if NETWORK_PATH.suffix.lower() == '.csv':
        edges = pd.read_csv(NETWORK_PATH)
    elif NETWORK_PATH.suffix.lower() in ['.parquet', '.pq']:
        edges = pd.read_parquet(NETWORK_PATH)
    else:
        raise ValueError('Network file must be CSV or parquet.')
    edges = normalize_edge_columns(edges)
    print('Loaded final network:', edges.shape)
else:
    edges = None
    print('No final combined network file found yet. Static/peer network cells will be placeholders until you provide it.')

if ALL_USERS_PATH is not None:
    all_users = pd.read_csv(ALL_USERS_PATH)
    print('Loaded all_users:', all_users.shape)
else:
    all_users = None
    print('No full all-users file provided. Peer time-varying variables will be computed only from observed modeled users.')

# %%
# Cell 7 — compute static network / ego features
if edges is not None:
    ego_ids = set(person_model['maid'])
    static_net = compute_static_network_features(
        edges,
        ego_ids=ego_ids,
        compute_betweenness=COMPUTE_APPROX_BETWEENNESS,
        betweenness_k=BETWEENNESS_K,
    )
else:
    static_net = pd.DataFrame({'maid': person_model['maid'].unique()})
    static_net['ego_degree'] = 0.0
    static_net['ego_strength_time'] = 0.0
    static_net['ego_strength_count'] = 0.0
    static_net['ego_avg_tie_time'] = 0.0
    static_net['ego_avg_tie_count'] = 0.0
    static_net['ego_betweenness_approx'] = 0.0

print(static_net.head())

# %%
# Cell 8 — merge static features into the person table
person_model = person_model.merge(static_net, on='maid', how='left')

# Scale selected static variables.
static_scale_cols = BG_STATIC_CANDIDATES + [
    'ego_degree', 'ego_strength_time', 'ego_avg_tie_time', 'ego_betweenness_approx'
]
for c in static_scale_cols:
    if c in person_model.columns:
        person_model[c + '_z'] = zscore(person_model[c])

print(person_model.head())

# %%
# Cell 9 — build person-period table
long_df = build_person_period(person_model, start_hour=START_HOUR, step_hr=STEP_HR)
print('long_df shape:', long_df.shape)
print(long_df.head())
print('Event count:', long_df['event'].sum())
print('Unique maids:', long_df['maid'].nunique())

# %%
# Cell 10 — add person-level static variables into long format
static_merge_cols = ['maid'] + [c for c in person_model.columns if c not in ['evtime']]
# Keep unique maid rows for merging
person_unique = person_model.drop_duplicates(subset=['maid']).copy()
long_df = long_df.merge(person_unique, on='maid', how='left')

# Baseline hazard terms
long_df['time_since_start_hr_sq'] = long_df['time_since_start_hr'] ** 2

print(long_df.head())

# %%
# Cell 11 — add dynamic own fire exposure
interval_starts = np.sort(long_df['t_start'].unique())
fire_long = compute_cumulative_fire_distance(person_unique[['maid', 'x_f', 'y_f']], fire, interval_starts)
long_df = long_df.merge(fire_long, on=['maid', 't_start'], how='left')
long_df['own_fire_dist_it_z'] = zscore(long_df['own_fire_dist_it'])

print(long_df[['maid', 't_start', 'own_fire_dist_it', 'own_fire_dist_it_z']].head())

# %%
# Cell 12 — add dynamic warning and order-stage variables
long_df = add_warning_and_order_stage(long_df, person_unique)
print(long_df[['maid', 't_start', 'warning_received_it', 'order_stage_it', 'any_order_it']].head(12))

# %%
# Cell 13 — build optional peer dynamic variables from the final network
if edges is not None:
    ego_ids = set(person_unique['maid'])
    directed_ego_edges = build_directed_ego_edges(edges, ego_ids=ego_ids)
    print('Directed ego->alter edges:', directed_ego_edges.shape)

    # Choose alters.
    # If all_users is available, use all alters from that file.
    # Otherwise use only the modeled users.
    if all_users is not None:
        needed = ['maid', 'x_f', 'y_f', 'warning', 'order_1', 'order_2', 'order_3', 'order_4']
        if 'evtime' in all_users.columns:
            needed += ['evtime']
        missing = [c for c in needed if c not in all_users.columns]
        if missing:
            raise ValueError(f'all_users is missing required columns: {missing}')
        alters = all_users[needed].copy()
    else:
        needed = ['maid', 'x_f', 'y_f', 'warning', 'order_1', 'order_2', 'order_3', 'order_4', 'evtime']
        alters = person_unique[needed].copy()

    for c in ['x_f', 'y_f', 'warning', 'order_1', 'order_2', 'order_3', 'order_4'] + (['evtime'] if 'evtime' in alters.columns else []):
        alters[c] = pd.to_numeric(alters[c], errors='coerce')

    alter_time = build_alter_time_table(alters, fire, interval_starts)
    peer_long = aggregate_peer_features(
        directed_ego_edges,
        alter_time,
        use_weighted=USE_WEIGHTED_PEERS,
        weight_col=WEIGHT_COL,
        include_peer_evacuation=INCLUDE_PEER_EVACUATION,
    )

    print('peer_long shape:', peer_long.shape)
    print(peer_long.head())

    long_df = long_df.merge(peer_long, on=['maid', 't_start'], how='left')
else:
    for c in ['peer_warning_share_it', 'peer_order_stage_mean_it', 'peer_any_order_share_it',
              'peer_fire_dist_mean_it', 'peer_degree_count', 'peer_evac_share_it', 'peer_known_evtime_n']:
        long_df[c] = np.nan

# Scale peer continuous variables if present
for c in ['peer_fire_dist_mean_it', 'peer_order_stage_mean_it', 'peer_warning_share_it',
          'peer_any_order_share_it', 'peer_evac_share_it', 'peer_degree_count']:
    if c in long_df.columns:
        long_df[c + '_z'] = zscore(long_df[c])

print(long_df.head())

# %%
# Cell 14 — final modeling table and missingness review
model_cols_preview = [
    'maid', 'event', 't_start', 'time_since_start_hr', 'time_since_start_hr_sq',
    'own_fire_dist_it_z', 'warning_received_it', 'order_stage_it',
    'Median_Household_Income_z', 'Perc_65plus_z', 'Perc_Under5_z',
    'Perc_RenterOccupied_Among_Occupied_z', 'Perc_MobileHomes_z', 'Perc_LimitedEnglish_HH_z',
    'ego_degree_z', 'ego_strength_time_z', 'ego_avg_tie_time_z',
    'peer_warning_share_it_z', 'peer_order_stage_mean_it_z', 'peer_fire_dist_mean_it_z',
    'peer_evac_share_it_z', 'peer_known_evtime_n'
]
model_cols_preview = [c for c in model_cols_preview if c in long_df.columns]
print(long_df[model_cols_preview].isna().mean().sort_values(ascending=False))

# Recommended first-pass model dataset:
# - keep only variables with acceptable missingness
main_vars = [
    'event', 'maid', 'time_since_start_hr', 'time_since_start_hr_sq',
    'own_fire_dist_it_z', 'warning_received_it', 'order_stage_it',
    'Median_Household_Income_z', 'Perc_65plus_z', 'Perc_Under5_z',
    'Perc_RenterOccupied_Among_Occupied_z', 'Perc_MobileHomes_z', 'Perc_LimitedEnglish_HH_z',
    'ego_degree_z', 'ego_strength_time_z',
]

# Add peer variables if available
for c in ['peer_warning_share_it_z', 'peer_order_stage_mean_it_z', 'peer_fire_dist_mean_it_z']:
    if c in long_df.columns:
        main_vars.append(c)

if INCLUDE_PEER_EVACUATION and 'peer_evac_share_it_z' in long_df.columns:
    main_vars += ['peer_evac_share_it_z', 'peer_known_evtime_n']

main_vars = [c for c in main_vars if c in long_df.columns]
model_df = long_df[main_vars].dropna().copy()
print('model_df shape:', model_df.shape)
print('event count in model_df:', model_df['event'].sum())

# %%
# Cell 15 — descriptive check: event distribution over time
interval_summary = long_df.groupby('t_start', as_index=False).agg(
    n_at_risk=('maid', 'nunique'),
    n_events=('event', 'sum')
)
interval_summary['hazard_empirical'] = interval_summary['n_events'] / interval_summary['n_at_risk']
print(interval_summary)

# %%
# Cell 16 — model formulas
# Main cloglog formula.
# You can simplify or expand this later.
formula_main = 'event ~ time_since_start_hr + time_since_start_hr_sq + own_fire_dist_it_z + warning_received_it + order_stage_it'

bg_terms = [
    'Median_Household_Income_z',
    'Perc_65plus_z',
    'Perc_Under5_z',
    'Perc_RenterOccupied_Among_Occupied_z',
    'Perc_MobileHomes_z',
    'Perc_LimitedEnglish_HH_z',
]
net_terms = ['ego_degree_z', 'ego_strength_time_z']
peer_terms = []
for c in ['peer_warning_share_it_z', 'peer_order_stage_mean_it_z', 'peer_fire_dist_mean_it_z',
          'peer_evac_share_it_z', 'peer_known_evtime_n']:
    if c in model_df.columns:
        peer_terms.append(c)

formula_main += ' + ' + ' + '.join([c for c in bg_terms + net_terms + peer_terms if c in model_df.columns])
print(formula_main)

# %%
# Cell 17 — fit the main cloglog model
res_cloglog = fit_glm_with_cluster(model_df, formula_main, link='cloglog')
print(res_cloglog.summary())

# %%
# Cell 18 — fit the robustness logit model
res_logit = fit_glm_with_cluster(model_df, formula_main, link='logit')
print(res_logit.summary())

# %%
# Cell 19 — tidy coefficient tables

def tidy_result(res, model_name: str) -> pd.DataFrame:
    out = pd.DataFrame({
        'term': res.params.index,
        'coef': res.params.values,
        'std_err': res.bse.values,
        'z': res.tvalues.values,
        'p_value': res.pvalues.values,
    })
    out['model'] = model_name
    return out

coef_tbl = pd.concat([
    tidy_result(res_cloglog, 'cloglog'),
    tidy_result(res_logit, 'logit'),
], ignore_index=True)
coef_tbl = coef_tbl.sort_values(['model', 'p_value'])
print(coef_tbl)

# %%
# Cell 20 — optional nested models for a cleaner paper structure
nested_formulas = {
    'M1_time_only': 'event ~ time_since_start_hr + time_since_start_hr_sq',
    'M2_own_exposure': 'event ~ time_since_start_hr + time_since_start_hr_sq + own_fire_dist_it_z + warning_received_it + order_stage_it',
    'M3_bg_context': 'event ~ time_since_start_hr + time_since_start_hr_sq + own_fire_dist_it_z + warning_received_it + order_stage_it'
                     + ' + ' + ' + '.join([c for c in bg_terms if c in model_df.columns]),
    'M4_bg_plus_static_network': 'event ~ time_since_start_hr + time_since_start_hr_sq + own_fire_dist_it_z + warning_received_it + order_stage_it'
                                 + ' + ' + ' + '.join([c for c in bg_terms + net_terms if c in model_df.columns]),
    'M5_full_main': formula_main,
}

nested_results = []
for name, fml in nested_formulas.items():
    try:
        r = fit_glm_with_cluster(model_df, fml, link='cloglog')
        nested_results.append({
            'model': name,
            'nobs': int(r.nobs),
            'llf': r.llf,
            'aic': r.aic,
        })
        print(f'Finished {name}')
    except Exception as e:
        print(f'Failed {name}: {e}')

nested_results = pd.DataFrame(nested_results)
print(nested_results)

# %%
# Cell 21 — save outputs
OUTPUT_DIR = DATA_DIR / 'campfire_discrete_time_outputs'
OUTPUT_DIR.mkdir(exist_ok=True)

long_df.to_csv(OUTPUT_DIR / 'person_period_long.csv', index=False)
model_df.to_csv(OUTPUT_DIR / 'model_df.csv', index=False)
coef_tbl.to_csv(OUTPUT_DIR / 'coef_table_main.csv', index=False)
interval_summary.to_csv(OUTPUT_DIR / 'interval_summary.csv', index=False)

print('Saved outputs to:', OUTPUT_DIR)

# %% [markdown]
# ## What to edit first when you adapt this notebook
# 
# 1. **NETWORK_PATH** — point this to your final combined network file.
# 2. **ALL_USERS_PATH** — add the large all-users file if you want peer warning/order/fire summaries over all alters.
# 3. **BG_STATIC_CANDIDATES** — adjust your block-group covariate set.
# 4. **COMPUTE_APPROX_BETWEENNESS** — keep False unless you really want approximate betweenness.
# 5. **USE_WEIGHTED_PEERS** — keep False for the main model; test True later as robustness.
# 6. **formula_main** — simplify or expand after seeing missingness and correlation.
# 
# ## Recommended interpretation language for the paper
# 
# > We estimate a discrete-time event-history model among the subset of residents for whom evacuation timing could be inferred from mobile device data. The model relates earlier versus later evacuation onset to time-varying fire and warning/order exposure, residential block-group context, and social-network features.
