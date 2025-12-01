"""
Featurizer for workflow tasks.
Loads data from:
 - /mnt/data/Workflow.csv        (task table: task_id, duration?, input_data, output_data, cpu_req, mem_req, owner, priority?)
 - /mnt/data/Dependency.csv      (edges: src, dst, data_size)
 - /mnt/data/RTT_Table1.csv      (pairwise network RTT or bandwidth between sites)
Produces:
 - pandas DataFrame with task-level features saved to data/processed/tasks_features.csv
"""
import os
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path

# default paths (you uploaded these)
WORKFLOW_CSV = "/mnt/data/Workflow.csv"
DEP_CSV = "/mnt/data/Dependency.csv"
RTT_CSV = "/mnt/data/RTT_Table1.csv"

OUT_DIR = "data/processed"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

def load_csv_if_exists(p):
    if os.path.exists(p):
        return pd.read_csv(p)
    return None

def build_graph_from_edges(task_df, dep_df):
    G = nx.DiGraph()
    # Add nodes
    for _, r in task_df.iterrows():
        task_id = str(r['task_id'])
        attrs = {
            'duration': r.get('duration', np.nan),
            'input_data': r.get('input_data', 0),
            'output_data': r.get('output_data', 0),
            'cpu_req': r.get('cpu_req', 1),
            'mem_req': r.get('mem_req', 256),
            'owner': r.get('owner', 'orgA'),
            'priority': r.get('priority', 1)
        }
        G.add_node(task_id, **attrs)
    # Add edges
    if dep_df is not None:
        for _, e in dep_df.iterrows():
            src = str(e['src'])
            dst = str(e['dst'])
            data_size = e.get('data_size', 0)
            if src in G.nodes and dst in G.nodes:
                G.add_edge(src, dst, data_size=data_size)
    return G

def compute_structural_features(G):
    # compute topological order and longest path lengths (approx critical-path)
    features = []
    # attempt longest path length per node: compute longest distance from any source
    # convert durations to weight
    order = list(nx.topological_sort(G)) if nx.is_directed_acyclic_graph(G) else list(G.nodes)
    # initialize longest upstream durations
    longest_up = {n: 0.0 for n in G.nodes()}
    for n in order:
        dur = float(G.nodes[n].get('duration', 0.0) if not np.isnan(G.nodes[n].get('duration', np.nan)) else 0.0)
        preds = list(G.predecessors(n))
        if preds:
            longest = max([longest_up[p] + float(G.nodes[n].get('duration', 0.0)) for p in preds])
            longest_up[n] = longest
        else:
            longest_up[n] = dur
    # children counts, parent counts, cumulative upstream/outgoing data
    for n, attrs in G.nodes(data=True):
        parents = list(G.predecessors(n))
        children = list(G.successors(n))
        total_in = sum([G.edges[p, n].get('data_size', 0) for p in parents]) if parents else 0
        total_out = sum([G.edges[n, c].get('data_size', 0) for c in children]) if children else 0
        # heuristic: degree centrality
        deg_in = len(parents)
        deg_out = len(children)
        features.append({
            'task_id': n,
            'duration': attrs.get('duration', np.nan),
            'input_data': attrs.get('input_data', 0),
            'output_data': attrs.get('output_data', 0),
            'total_incoming': total_in,
            'total_outgoing': total_out,
            'n_parents': deg_in,
            'n_children': deg_out,
            'cpu_req': attrs.get('cpu_req', 1),
            'mem_req': attrs.get('mem_req', 256),
            'owner': attrs.get('owner', 'orgA'),
            'priority': attrs.get('priority', 1),
            'longest_upstream_dur': longest_up.get(n, 0)
        })
    return pd.DataFrame(features)

def compute_proxy_score(df, rtt_df=None):
    """
    Create initial proxy scheduling score label (C target).
    Score ranges [0,1] where higher = more preferable to schedule early/locally.
    Heuristic: prefer tasks with:
      - smaller output data to move (data-local)
      - higher priority
      - lower duration (fast wins)
      - lower privacy level penalized (if privacy known)
    We'll normalise and weight features.
    """
    # ensure numeric
    df = df.copy()
    # simple normalization helpers
    def norm(series):
        vmin = series.min()
        vmax = series.max()
        if vmax == vmin:
            return np.ones_like(series) * 0.5
        return (series - vmin) / (vmax - vmin)
    score = 0.0
    w_data = 0.4
    w_priority = 0.3
    w_duration = 0.2
    w_deg = 0.1

    score = w_data * (1 - norm(df['total_outgoing'])) \
            + w_priority * norm(df['priority']) \
            + w_duration * (1 - norm(df['duration'].fillna(df['duration'].median()))) \
            + w_deg * (1 - norm(df['n_children']))
    # clip
    df['sched_score_proxy'] = np.clip(score, 0, 1)
    return df

def save_features(df, path=os.path.join(OUT_DIR, "tasks_features.csv")):
    df.to_csv(path, index=False)
    print("Saved features to", path)

def run_feature_pipeline():
    print("Loading CSVs (if present)...")
    wf = load_csv_if_exists(WORKFLOW_CSV)
    dep = load_csv_if_exists(DEP_CSV)
    rtt = load_csv_if_exists(RTT_CSV)
    if wf is None:
        # fallback: generate a tiny synthetic example
        print("Workflow.csv not found. Generating small synthetic workflow for demo.")
        wf = pd.DataFrame([{
            'task_id': i,
            'duration': int(abs(30 + 10*np.random.randn())),
            'input_data': int(abs(50 + 20*np.random.randn())),
            'output_data': int(abs(20 + 10*np.random.randn())),
            'cpu_req': 1,
            'mem_req': 512,
            'owner': np.random.choice(['orgA','orgB']),
            'priority': np.random.randint(1,4)
        } for i in range(30)])
    if dep is None:
        # generate simple chain-ish dependencies
        dep_list = []
        for i in range(max(1, len(wf)//3)):
            src = np.random.randint(0, len(wf)-1)
            dst = min(len(wf)-1, src + np.random.randint(1,4))
            dep_list.append({'src': src, 'dst': dst, 'data_size': int(abs(100 + 50*np.random.randn()))})
        dep = pd.DataFrame(dep_list)

    # ensure task ids are strings
    wf['task_id'] = wf['task_id'].astype(str)
    dep['src'] = dep['src'].astype(str)
    dep['dst'] = dep['dst'].astype(str)

    G = build_graph_from_edges(wf, dep)
    df_feats = compute_structural_features(G)
    df_feats = compute_proxy_score(df_feats, rtt_df=rtt)
    save_features(df_feats)
    return df_feats

if __name__ == "__main__":
    df = run_feature_pipeline()
    print(df.head())
