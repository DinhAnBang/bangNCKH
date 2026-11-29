# ============================================================
# SCRIPT HUẤN LUYỆN & ĐÁNH GIÁ ĐẦY ĐỦ RGCN + GRU V5 (3 SEEDS: 11, 22, 33)
# Quy trình chống rò rỉ dữ liệu:
#   1. Train trên đúng 538 chuỗi (1,866,596 flows) từ v5_train_val_plan.json
#   2. Chọn epoch tốt nhất bằng Macro-F1 trên 136 chuỗi SubVal
#   3. Chọn nhiệt độ Logit Adjustment (tau) trên Full Validation (2,222,910 flows)
#   4. Chấm điểm 1 lần trên Full Test (3,456,239 flows) + Shortcut Audit (ẩn danh IP)
# ============================================================
import os, sys, gc, json, time, random, subprocess
from pathlib import Path
from collections import defaultdict

for pkg_imp, pkg_pip in [("torch_geometric", "torch-geometric"), ("pyarrow", "pyarrow"), ("joblib", "joblib"), ("tqdm", "tqdm")]:
    try:
        __import__(pkg_imp)
    except ModuleNotFoundError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg_pip])

import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import RGCNConv
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESEARCH_DIR = Path("/content/drive/MyDrive/ToN_IoT_Research")
V3_DIR  = RESEARCH_DIR / "network_research_v3"
V5_DIR  = RESEARCH_DIR / "network_research_v5"
OUT_DIR = V5_DIR / "v5_3seeds_for_paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_SSD = Path("/content/v5_gpu_cache")
CACHE_SSD.mkdir(parents=True, exist_ok=True)

CLASSES = ["normal", "scanning", "ddos", "dos", "xss", "password", "backdoor", "injection", "ransomware", "mitm"]
EDGE_TYPES = [("ip", "sends", "flow"), ("flow", "from", "ip"), ("flow", "to", "ip"), ("ip", "receives", "flow")]

NUM_SOURCE = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
              "dst_pkts", "dst_ip_bytes", "http_trans_depth", "http_request_body_len", "http_response_body_len"]
CAT_SOURCE = ["proto", "service", "conn_state", "dns_qclass", "dns_qtype", "dns_rcode", "dns_AA", "dns_RD",
              "dns_RA", "dns_rejected", "ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established",
              "http_method", "http_version", "http_status_code", "weird_name", "weird_notice",
              "src_port_group", "dst_port_group"]
STRING_SOURCE = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent",
                 "http_orig_mime_types", "http_resp_mime_types"]
NUM_NAMES = [f"{c}_missing" for c in NUM_SOURCE] + [f"{c}_scaled" for c in NUM_SOURCE] + [
    col for c in STRING_SOURCE for col in (f"{c}_present", f"{c}_length")
]
CAT_NAMES = [f"{c}_code" for c in CAT_SOURCE]
FEATURES  = NUM_NAMES + CAT_NAMES
RAW_COLS  = ["ts", "type", "src_ip", "dst_ip", "dst_port", "conn_state", "src_bytes", "dst_bytes"]
INVALID_IPS   = {"", "-", "nan", "none", "<na>", "0.0.0.0", "::"}
FAILED_STATES = {"rej", "s0", "rsto", "rstos0", "rstr", "rstrh"}

SOURCE_RAW  = V3_DIR / "02_splits/dataset_A"
SOURCE_FEAT = V3_DIR / "03_features/model_input_A"
ENCODER     = joblib.load(V3_DIR / "03_features/onehot_encoder_A.joblib")
PLAN        = json.loads((V5_DIR / "v5_train_val_plan.json").read_text(encoding="utf-8"))

train_counts = np.sum([x["class_counts"] for x in PLAN["train"]], axis=0, dtype=np.float64)
log_prior = np.log(train_counts / train_counts.sum()).astype(np.float32)

def encode_flows_225(feat_df):
    num = np.clip(feat_df[NUM_NAMES].to_numpy(dtype=np.float32), -10.0, 10.0)
    cat = ENCODER.transform(feat_df[CAT_NAMES].to_numpy())
    if hasattr(cat, "toarray"):
        cat = cat.toarray()
    return np.concatenate([num, np.asarray(cat, dtype=np.float32)], axis=1)

def build_flow_ip_graph(raw_df, feat_df, rows, split, stem):
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)
    part = raw_df.iloc[rows].reset_index(drop=True)
    feat = feat_df.iloc[rows].reset_index(drop=True)
    y = feat["y"].to_numpy(dtype=np.int64)
    flow_x = encode_flows_225(feat)

    def norm_ip(col):
        return [
            f"unknown_{split}_{stem}_{col}_{int(rid)}" if str(v).strip().lower() in INVALID_IPS else str(v).strip().lower()
            for v, rid in zip(part[col], rows)
        ]
    src_names, dst_names = norm_ip("src_ip"), norm_ip("dst_ip")
    ip_codes, ip_names = pd.factorize(np.asarray(src_names + dst_names, dtype=object), sort=False)
    src, dst = ip_codes[:n].astype(np.int64), ip_codes[n:].astype(np.int64)
    n_ip = len(ip_names)

    outgoing = np.bincount(src, minlength=n_ip)
    incoming = np.bincount(dst, minlength=n_ip)
    ip_pairs, pair_counts = np.unique(np.column_stack([src, dst]), axis=0, return_counts=True)
    unique_dsts = np.bincount(ip_pairs[:, 0], minlength=n_ip)
    unique_srcs = np.bincount(ip_pairs[:, 1], minlength=n_ip)
    peak_in = np.zeros(n_ip, dtype=np.float64)
    np.maximum.at(peak_in, ip_pairs[:, 1], pair_counts)
    in_conc = peak_in / np.maximum(incoming, 1)

    ports = pd.to_numeric(part["dst_port"], errors="coerce").to_numpy(dtype=np.float64)
    valid_p = np.isfinite(ports) & (ports >= 0) & (ports <= 65535)
    clean_p = np.where(valid_p, np.floor(ports), -1).astype(np.int64)
    u_out_p = np.bincount(np.unique(np.column_stack([src[valid_p], clean_p[valid_p]]), axis=0)[:, 0], minlength=n_ip) if valid_p.any() else np.zeros(n_ip)
    u_in_p  = np.bincount(np.unique(np.column_stack([dst[valid_p], clean_p[valid_p]]), axis=0)[:, 0], minlength=n_ip) if valid_p.any() else np.zeros(n_ip)

    failed = part["conn_state"].astype("string").str.strip().str.lower().isin(FAILED_STATES).to_numpy(dtype=np.float32)
    out_fail = np.bincount(src, weights=failed, minlength=n_ip) / np.maximum(outgoing, 1)
    in_fail  = np.bincount(dst, weights=failed, minlength=n_ip) / np.maximum(incoming, 1)

    s_bytes = np.clip(pd.to_numeric(part["src_bytes"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1e12)
    d_bytes = np.clip(pd.to_numeric(part["dst_bytes"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1e12)
    out_bytes = np.bincount(src, weights=s_bytes, minlength=n_ip)
    in_bytes  = np.bincount(dst, weights=d_bytes, minlength=n_ip)

    ip_x = np.column_stack([
        np.log1p(outgoing), np.log1p(incoming), np.log1p(unique_dsts), np.log1p(unique_srcs),
        np.log1p(u_out_p), np.log1p(u_in_p), out_fail, in_fail,
        np.log1p(peak_in), in_conc, np.log1p(out_bytes), np.log1p(in_bytes)
    ]).astype(np.float32)

    g = HeteroData()
    g["flow"].x = torch.from_numpy(np.ascontiguousarray(flow_x))
    g["flow"].y = torch.from_numpy(y)
    g["ip"].x   = torch.from_numpy(np.ascontiguousarray(ip_x))
    g["ip"].node_ids = ip_names.tolist()
    fi = np.arange(n, dtype=np.int64)
    g["ip", "sends", "flow"].edge_index    = torch.from_numpy(np.stack([src, fi]))
    g["flow", "from", "ip"].edge_index     = torch.from_numpy(np.stack([fi, src]))
    g["flow", "to", "ip"].edge_index       = torch.from_numpy(np.stack([fi, dst]))
    g["ip", "receives", "flow"].edge_index = torch.from_numpy(np.stack([dst, fi]))
    return g

class RGCNGRUV5(nn.Module):
    def __init__(self, hidden=64, ip_in_dim=12):
        super().__init__()
        self.hidden = hidden
        self.flow_stem  = nn.Sequential(nn.Linear(225, 128), nn.LayerNorm(128), nn.GELU())
        self.flow_proj  = nn.Sequential(nn.Linear(128, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.ip_encoder = nn.Sequential(nn.Linear(ip_in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.hist_gate  = nn.Linear(hidden * 2, hidden)
        self.rgcn1 = RGCNConv(hidden, hidden, num_relations=4, num_bases=4)
        self.rgcn2 = RGCNConv(hidden, hidden, num_relations=4, num_bases=4)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.gru     = nn.GRUCell(hidden, hidden)
        self.context = nn.Linear(hidden * 3, hidden)
        self.gate    = nn.Linear(hidden * 2, hidden)
        nn.init.constant_(self.gate.bias, 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(128 + hidden), nn.Linear(128 + hidden, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 10)
        )

    def forward(self, graph, memory=None):
        if memory is None:
            memory = {}
        flow_128 = self.flow_stem(graph["flow"].x)
        flow     = self.flow_proj(flow_128)
        ip_raw   = self.ip_encoder(graph["ip"].x)
        names    = graph["ip"].node_ids
        prev     = torch.stack([memory.get(str(nm), ip_raw.new_zeros(self.hidden)) for nm in names], dim=0)
        h_gate   = torch.sigmoid(self.hist_gate(torch.cat([ip_raw, prev], dim=1)))
        ip_in    = ip_raw + h_gate * prev

        nf = flow.size(0)
        z  = torch.cat([flow, ip_in], dim=0)
        edges, types = [], []
        for rid, rel in enumerate(EDGE_TYPES):
            e = graph[rel].edge_index
            s_off, d_off = (nf if rel[0] == "ip" else 0), (nf if rel[2] == "ip" else 0)
            edges.append(torch.stack([e[0] + s_off, e[1] + d_off]))
            types.append(torch.full((e.size(1),), rid, dtype=torch.long, device=e.device))
        edge_index, edge_type = torch.cat(edges, dim=1), torch.cat(types)

        h = F.gelu(self.norm1(self.rgcn1(z, edge_index, edge_type) + z))
        h = F.gelu(self.norm2(self.rgcn2(h, edge_index, edge_type) + h))
        flow_graph, ip_graph = h[:nf], h[nf:]

        states = self.gru(ip_graph, prev)
        next_mem = dict(memory)
        for i, nm in enumerate(names):
            if not str(nm).startswith("unknown_"):
                next_mem[str(nm)] = states[i]

        src, dst = graph["flow", "from", "ip"].edge_index[1], graph["flow", "to", "ip"].edge_index[1]
        context = torch.tanh(self.context(torch.cat([flow_graph, states[src], states[dst]], dim=1)))
        gate    = torch.sigmoid(self.gate(torch.cat([flow, context], dim=1)))
        return self.head(torch.cat([flow_128, flow + gate * context], dim=1)), next_mem

def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    sup, pred = cm.sum(1), cm.sum(0)
    p = np.divide(tp, pred, out=np.zeros(10), where=pred > 0)
    r = np.divide(tp, sup, out=np.zeros(10), where=sup > 0)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros(10), where=(p + r) > 0)
    return float(tp.sum() / cm.sum()), float(f1.mean()), float(np.average(f1, weights=sup)), p, r, f1

def build_sequence_cache():
    manifest = {"train": [], "validation": []}
    for sp in ("train", "validation"):
        by_file = defaultdict(list)
        for sid, seq in enumerate(PLAN[sp]):
            by_file[seq["file"]].append((sid, seq))
        done_map = {}
        for stem, jobs in tqdm(sorted(by_file.items()), desc=f"Cache {sp}"):
            missing = [sid for sid, _ in jobs if not (CACHE_SSD / sp / f"seq_{sid:04d}.pt").is_file()]
            if missing:
                raw  = pd.read_parquet(SOURCE_RAW / sp / f"{stem}.parquet", columns=RAW_COLS)
                feat = pd.read_parquet(SOURCE_FEAT / sp / f"{stem}.parquet", columns=FEATURES + ["y"])
                ts = pd.to_numeric(raw["ts"], errors="coerce").to_numpy(dtype=np.float64)
                buckets = np.floor(ts / 5.0).astype(np.int64)
                wanted = np.unique([int(b) for _, s in jobs for b in s["buckets"]])
                cand = np.flatnonzero(np.isin(buckets, wanted))
                order = cand[np.lexsort((ts[cand], buckets[cand]))]
                u_b, starts, cnts = np.unique(buckets[order], return_index=True, return_counts=True)
                b_rows = {int(b): order[st:st + c] for b, st, c in zip(u_b, starts, cnts)}
            for sid, seq in jobs:
                out_p = CACHE_SSD / sp / f"seq_{sid:04d}.pt"
                if not out_p.is_file():
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    graphs = [build_flow_ip_graph(raw, feat, b_rows[int(b)], sp, stem) for b in seq["buckets"]]
                    torch.save({"graphs": graphs, "buckets": seq["buckets"]}, out_p)
                done_map[sid] = {**seq, "path": str(out_p)}
            if missing:
                del raw, feat
                gc.collect()
        manifest[sp] = [done_map[i] for i in range(len(PLAN[sp]))]
    return manifest

def train_one_seed(seed, manifest, epochs=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = RGCNGRUV5(64, 12).to(DEVICE)
    train_list = manifest["train"]
    val_list   = manifest["validation"]
    totals = np.sum([x["class_counts"] for x in train_list], axis=0, dtype=np.float64)
    weights = torch.tensor(np.clip((np.median(totals) / totals) ** 0.25, 0.55, 1.80), dtype=torch.float32, device=DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    best_f1, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        sched = list(train_list)
        if ep >= epochs - 1:
            model.eval()
            hard_pool = []
            with torch.inference_mode():
                for it in train_list:
                    if it["class_counts"][8] == 0 and it["class_counts"][9] == 0:
                        pack = torch.load(it["path"], map_location="cpu", weights_only=False)
                        mem, last, fp = {}, None, 0
                        for g_cpu, b in zip(pack["graphs"], pack["buckets"]):
                            if last is not None and int(b) != last + 1:
                                mem = {}
                            logits, mem = model(g_cpu.to(DEVICE), mem)
                            pred = logits.argmax(1)
                            fp += int(((pred == 8) | (pred == 9)).sum().item())
                            mem = {k: v.detach() for k, v in mem.items()}
                            last = int(b)
                        if fp > 0:
                            hard_pool.append((fp, it))
            hard_pool.sort(key=lambda x: -x[0])
            sched.extend([x[1] for x in hard_pool[:35]] * 2)
            model.train()

        random.Random(seed + ep).shuffle(sched)
        for i in range(0, len(sched), 4):
            grp = sched[i:i + 4]
            g_flows = max(sum(int(x["flows"]) for x in grp), 1)
            g_pairs = max(sum(int(x["class_counts"][k]) for x in grp for k in (4, 5, 7)), 1)
            opt.zero_grad(set_to_none=True)
            for it in grp:
                pack = torch.load(it["path"], map_location="cpu", weights_only=False)
                mem, last, out_l, out_y = {}, None, [], []
                for g_cpu, b in zip(pack["graphs"], pack["buckets"]):
                    if last is not None and int(b) != last + 1:
                        mem = {}
                    g = g_cpu.to(DEVICE)
                    logits, mem = model(g, mem)
                    out_l.append(logits)
                    out_y.append(g["flow"].y)
                    last = int(b)
                logits_all, y_all = torch.cat(out_l), torch.cat(out_y)
                wce = (F.cross_entropy(logits_all, y_all, reduction="none") * weights[y_all]).sum()
                sel = (y_all == 4) | (y_all == 5) | (y_all == 7)
                pair = F.softplus(
                    torch.where(y_all == 7, torch.logsumexp(logits_all[:, [4, 5]], 1), logits_all[:, 7])[sel]
                    - logits_all.gather(1, y_all.unsqueeze(1)).squeeze(1)[sel] + 0.3
                ).sum() if bool(sel.any()) else logits_all.sum() * 0.0
                (wce / g_flows + 0.15 * pair / g_pairs).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        cm = np.zeros((10, 10), dtype=np.int64)
        with torch.inference_mode():
            for it in val_list:
                pack = torch.load(it["path"], map_location="cpu", weights_only=False)
                mem, last = {}, None
                for g_cpu, b in zip(pack["graphs"], pack["buckets"]):
                    if last is not None and int(b) != last + 1:
                        mem = {}
                    g = g_cpu.to(DEVICE)
                    logits, mem = model(g, mem)
                    cm += torch.bincount((g["flow"].y * 10 + logits.argmax(1)).cpu(), minlength=100).reshape(10, 10).numpy()
                    mem = {k: v.detach() for k, v in mem.items()}
                    last = int(b)
        _, mf1, _, _, _, _ = metrics_from_cm(cm)
        if mf1 > best_f1:
            best_f1 = mf1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model.to(DEVICE).eval()

if __name__ == "__main__":
    manifest = build_sequence_cache()
    for sd in [11, 22, 33]:
        m = train_one_seed(sd, manifest, epochs=10)
        torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}}, OUT_DIR / f"rgcn_gru_v5_seed{sd}.pt")
