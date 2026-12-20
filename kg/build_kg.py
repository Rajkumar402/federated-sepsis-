"""Build a curated clinical knowledge graph over the 40 PhysioNet variables + Sepsis.

Nodes (41 total):
  - Indices 0..39: the 40 PhysioNet 2019 clinical variables (8 vitals, 26 labs, 6 demographics)
  - Index 40: explicit `Sepsis` clinical target/prototype node

Edges encode bidirectional clinical relationships grouped by relation type:
  - sepsis_marker (Sepsis-3 / SOFA / SIRS / qSOFA diagnostic links)
  - hemodynamic (cardiovascular coupling, perfusion, shock physiology)
  - respiratory_acid_base (oxygenation, ventilation, acid-base compensation)
  - renal_metabolic (kidney function, electrolytes, glycemic stress)
  - hepatic_coagulation (liver dysfunction, DIC/coagulopathy, inflammation)
  - demographic_context (age/sex baselines and ICU exposure context)

Exports:
  - `kg/sepsis_kg.pt`: PyTorch dictionary with `edge_index`, `edge_weight`,
    `edge_type`, `node_features`, `node_names`, `node_groups`, `relation_names`.
  - `kg/sepsis_kg.graphml`: NetworkX export (when `networkx` is installed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    KG_DIR,
    KG_NODE_NAMES,
    KG_NODE_TO_IDX,
    NODE_GROUP_MAP,
    NODE_GROUP_NAMES,
    NUM_KG_NODES,
    SEPSIS_NODE_NAME,
)

RELATION_NAMES: List[str] = [
    "sepsis_marker",
    "hemodynamic",
    "respiratory_acid_base",
    "renal_metabolic",
    "hepatic_coagulation",
    "demographic_context",
]
RELATION_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(RELATION_NAMES)}

# (source, target, relation_type, clinical_weight)
CLINICAL_EDGES: List[Tuple[str, str, str, float]] = [
    # --- Sepsis-3 / SOFA / qSOFA / SIRS diagnostic markers ---
    ("Lactate", SEPSIS_NODE_NAME, "sepsis_marker", 1.00),
    ("MAP", SEPSIS_NODE_NAME, "sepsis_marker", 0.95),
    ("SBP", SEPSIS_NODE_NAME, "sepsis_marker", 0.90),
    ("Resp", SEPSIS_NODE_NAME, "sepsis_marker", 0.90),
    ("HR", SEPSIS_NODE_NAME, "sepsis_marker", 0.85),
    ("Temp", SEPSIS_NODE_NAME, "sepsis_marker", 0.85),
    ("WBC", SEPSIS_NODE_NAME, "sepsis_marker", 0.85),
    ("Creatinine", SEPSIS_NODE_NAME, "sepsis_marker", 0.85),
    ("Platelets", SEPSIS_NODE_NAME, "sepsis_marker", 0.85),
    ("Bilirubin_total", SEPSIS_NODE_NAME, "sepsis_marker", 0.80),
    ("O2Sat", SEPSIS_NODE_NAME, "sepsis_marker", 0.80),
    ("FiO2", SEPSIS_NODE_NAME, "sepsis_marker", 0.75),
    ("pH", SEPSIS_NODE_NAME, "sepsis_marker", 0.75),
    ("BaseExcess", SEPSIS_NODE_NAME, "sepsis_marker", 0.70),
    ("HCO3", SEPSIS_NODE_NAME, "sepsis_marker", 0.70),
    ("PaCO2", SEPSIS_NODE_NAME, "sepsis_marker", 0.65),
    ("BUN", SEPSIS_NODE_NAME, "sepsis_marker", 0.65),
    ("Glucose", SEPSIS_NODE_NAME, "sepsis_marker", 0.60),
    ("PTT", SEPSIS_NODE_NAME, "sepsis_marker", 0.60),
    ("Fibrinogen", SEPSIS_NODE_NAME, "sepsis_marker", 0.60),
    ("TroponinI", SEPSIS_NODE_NAME, "sepsis_marker", 0.55),
    ("Age", SEPSIS_NODE_NAME, "sepsis_marker", 0.55),
    ("ICULOS", SEPSIS_NODE_NAME, "sepsis_marker", 0.50),
    # --- Hemodynamic & shock physiology ---
    ("HR", "MAP", "hemodynamic", 0.90),
    ("HR", "SBP", "hemodynamic", 0.85),
    ("SBP", "MAP", "hemodynamic", 0.95),
    ("DBP", "MAP", "hemodynamic", 0.95),
    ("SBP", "DBP", "hemodynamic", 0.85),
    ("Lactate", "MAP", "hemodynamic", 0.90),
    ("Lactate", "SBP", "hemodynamic", 0.85),
    ("Lactate", "HR", "hemodynamic", 0.80),
    ("TroponinI", "HR", "hemodynamic", 0.65),
    ("TroponinI", "MAP", "hemodynamic", 0.65),
    ("MAP", "Creatinine", "hemodynamic", 0.80),
    # --- Respiratory & acid-base balance ---
    ("O2Sat", "SaO2", "respiratory_acid_base", 0.95),
    ("O2Sat", "FiO2", "respiratory_acid_base", 0.85),
    ("O2Sat", "Resp", "respiratory_acid_base", 0.85),
    ("SaO2", "FiO2", "respiratory_acid_base", 0.80),
    ("Resp", "PaCO2", "respiratory_acid_base", 0.85),
    ("Resp", "EtCO2", "respiratory_acid_base", 0.85),
    ("PaCO2", "EtCO2", "respiratory_acid_base", 0.90),
    ("PaCO2", "pH", "respiratory_acid_base", 0.95),
    ("HCO3", "pH", "respiratory_acid_base", 0.95),
    ("BaseExcess", "HCO3", "respiratory_acid_base", 0.95),
    ("BaseExcess", "pH", "respiratory_acid_base", 0.90),
    ("Lactate", "pH", "respiratory_acid_base", 0.90),
    ("Lactate", "BaseExcess", "respiratory_acid_base", 0.90),
    ("Lactate", "HCO3", "respiratory_acid_base", 0.85),
    # --- Renal & metabolic ---
    ("BUN", "Creatinine", "renal_metabolic", 0.95),
    ("Creatinine", "Potassium", "renal_metabolic", 0.80),
    ("Creatinine", "HCO3", "renal_metabolic", 0.70),
    ("Creatinine", "Phosphate", "renal_metabolic", 0.65),
    ("BUN", "Glucose", "renal_metabolic", 0.55),
    ("Calcium", "Phosphate", "renal_metabolic", 0.75),
    ("Calcium", "Magnesium", "renal_metabolic", 0.70),
    ("Potassium", "Magnesium", "renal_metabolic", 0.75),
    ("Potassium", "pH", "renal_metabolic", 0.75),
    ("Chloride", "HCO3", "renal_metabolic", 0.80),
    ("Chloride", "pH", "renal_metabolic", 0.70),
    ("Glucose", "Potassium", "renal_metabolic", 0.60),
    # --- Hepatic, hematologic, coagulation & inflammation ---
    ("AST", "Alkalinephos", "hepatic_coagulation", 0.80),
    ("Bilirubin_direct", "Bilirubin_total", "hepatic_coagulation", 0.95),
    ("Bilirubin_total", "AST", "hepatic_coagulation", 0.80),
    ("Bilirubin_total", "Alkalinephos", "hepatic_coagulation", 0.75),
    ("Hct", "Hgb", "hepatic_coagulation", 0.95),
    ("Platelets", "Fibrinogen", "hepatic_coagulation", 0.85),
    ("Platelets", "PTT", "hepatic_coagulation", 0.85),
    ("Fibrinogen", "PTT", "hepatic_coagulation", 0.80),
    ("WBC", "Temp", "hepatic_coagulation", 0.85),
    ("WBC", "Platelets", "hepatic_coagulation", 0.70),
    ("WBC", "HR", "hepatic_coagulation", 0.75),
    ("WBC", "Resp", "hepatic_coagulation", 0.70),
    # --- Demographic & administrative context ---
    ("Age", "Creatinine", "demographic_context", 0.60),
    ("Age", "BUN", "demographic_context", 0.55),
    ("Age", "SBP", "demographic_context", 0.55),
    ("Age", "HR", "demographic_context", 0.50),
    ("Gender", "Hgb", "demographic_context", 0.60),
    ("Gender", "Hct", "demographic_context", 0.60),
    ("Gender", "Creatinine", "demographic_context", 0.55),
    ("Unit1", "Unit2", "demographic_context", 0.70),
    ("HospAdmTime", "ICULOS", "demographic_context", 0.55),
    ("Unit1", "ICULOS", "demographic_context", 0.45),
    ("Unit2", "ICULOS", "demographic_context", 0.45),
]


def build_knowledge_graph() -> Dict[str, object]:
    """Construct tensor representation of the medical knowledge graph."""
    src_list: List[int] = []
    dst_list: List[int] = []
    weight_list: List[float] = []
    rel_list: List[int] = []

    seen = set()
    for u_name, v_name, rel_name, w in CLINICAL_EDGES:
        u = KG_NODE_TO_IDX[u_name]
        v = KG_NODE_TO_IDX[v_name]
        rel_id = RELATION_TO_ID[rel_name]
        # Add both directions so messages flow symmetrically across clinical pairs
        for s, t in ((u, v), (v, u)):
            if (s, t) not in seen:
                seen.add((s, t))
                src_list.append(s)
                dst_list.append(t)
                weight_list.append(float(w))
                rel_list.append(rel_id)

    # Add self-loops with unit weight
    for i in range(NUM_KG_NODES):
        src_list.append(i)
        dst_list.append(i)
        weight_list.append(1.0)
        rel_list.append(-1)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(weight_list, dtype=torch.float32)
    edge_type = torch.tensor(rel_list, dtype=torch.long)

    # Node structural features: [one-hot group (4), norm_degree (1), norm_weighted_degree (1)]
    num_groups = len(NODE_GROUP_NAMES)
    node_features = torch.zeros((NUM_KG_NODES, num_groups + 2), dtype=torch.float32)
    deg = torch.zeros(NUM_KG_NODES, dtype=torch.float32)
    w_deg = torch.zeros(NUM_KG_NODES, dtype=torch.float32)

    for s, t, w, r in zip(src_list, dst_list, weight_list, rel_list):
        if r >= 0:  # exclude self-loops from degree counts
            deg[t] += 1.0
            w_deg[t] += w

    max_deg = max(float(deg.max().item()), 1.0)
    max_w_deg = max(float(w_deg.max().item()), 1.0)
    for i, name in enumerate(KG_NODE_NAMES):
        node_features[i, NODE_GROUP_MAP[name]] = 1.0
        node_features[i, num_groups] = deg[i] / max_deg
        node_features[i, num_groups + 1] = w_deg[i] / max_w_deg

    return {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_type": edge_type,
        "node_features": node_features,
        "node_names": KG_NODE_NAMES,
        "node_groups": [NODE_GROUP_MAP[n] for n in KG_NODE_NAMES],
        "relation_names": RELATION_NAMES,
    }


def save_graph(output_dir: Path = KG_DIR) -> Dict[str, object]:
    """Build and save the knowledge graph (.pt and optional .graphml)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kg_data = build_knowledge_graph()
    pt_path = output_dir / "sepsis_kg.pt"
    torch.save(kg_data, pt_path)

    directed_edges = int((kg_data["edge_type"] >= 0).sum().item())
    print(
        f"Saved knowledge graph to {pt_path} | "
        f"nodes={NUM_KG_NODES} | undirected_clinical_edges={directed_edges // 2} | "
        f"total_directed_with_self_loops={kg_data['edge_index'].shape[1]}"
    )

    try:
        import networkx as nx

        G = nx.Graph()
        for i, name in enumerate(KG_NODE_NAMES):
            G.add_node(name, node_idx=i, group=NODE_GROUP_NAMES[NODE_GROUP_MAP[name]])
        for u_name, v_name, rel_name, w in CLINICAL_EDGES:
            G.add_edge(u_name, v_name, relation=rel_name, weight=float(w))
        gml_path = output_dir / "sepsis_kg.graphml"
        nx.write_graphml(G, gml_path)
        print(f"Saved NetworkX GraphML export to {gml_path}")
    except ImportError:
        print("networkx not installed; skipped .graphml export (PyTorch .pt graph is ready).")

    return kg_data


def build_random_ablation_kg(
    kg_data: Dict[str, object],
    seed: int = 42,
) -> Dict[str, object]:
    """Return a degree-count-matched randomized graph for scientific KG ablation.

    Preserves the exact 41 nodes, self-loops, edge weights, and relation types
    while randomly shuffling non-self-loop endpoints so you can test whether
    *clinical relationships* outperform arbitrary graph topology.
    """
    gen = torch.Generator().manual_seed(seed)
    edge_index: torch.Tensor = kg_data["edge_index"].clone()  # type: ignore[union-attr]
    edge_weight: torch.Tensor = kg_data["edge_weight"].clone()  # type: ignore[union-attr]
    edge_type: torch.Tensor = kg_data["edge_type"].clone()  # type: ignore[union-attr]
    num_nodes = len(KG_NODE_NAMES)

    non_self = torch.where(edge_type >= 0)[0]
    perm_src = torch.randint(0, num_nodes, (len(non_self),), generator=gen)
    perm_dst = torch.randint(0, num_nodes, (len(non_self),), generator=gen)
    edge_index[0, non_self] = perm_src
    edge_index[1, non_self] = perm_dst

    return {
        **kg_data,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_type": edge_type,
        "ablation": "random",
    }


def load_or_build_kg(kg_path: Path | None = None) -> Dict[str, object]:
    """Load `kg/sepsis_kg.pt` if present, otherwise build it on the fly."""
    path = kg_path or (KG_DIR / "sepsis_kg.pt")
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    return build_knowledge_graph()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the clinical sepsis knowledge graph.")
    parser.add_argument("--output-dir", type=Path, default=KG_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_graph(args.output_dir)
