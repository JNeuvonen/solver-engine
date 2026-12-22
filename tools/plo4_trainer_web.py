#!/usr/bin/env python3
"""Interactive HU PLO4 100bb Flop Trainer (Web UI) over solved .plostr + .plorng files.

Usage:
  python3 plo4_trainer_web.py --solved-dir /home/jneuv/monker_5k_plo4_3bp/solved \
      --config /home/jneuv/monker_5k_plo4_3bp/tree_config.json --port 8770
"""
import argparse
import glob
import http.server
import json
import math
import os
import random
import socketserver
import struct
import subprocess
import sys

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
SUIT_SYM = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}


def ncr(n, k):
    return math.comb(n, k) if n >= k >= 0 else 0


def card_to_str(c):
    return RANKS[c >> 2] + SUITS[c & 3]


def parse_card(s):
    return (RANKS.index(s[0]) << 2) | SUITS.index(s[1])


def load_plorng(path):
    with open(path, "rb") as f:
        magic, cnt = struct.unpack("<II", f.read(8))
        assert magic == 0x504C4F34 and cnt == 270725
        return np.frombuffer(f.read(cnt * 4), dtype=np.float32).copy()


def project_270k_to_211k(board_cards, r270k):
    loc_to_card = [c for c in range(52) if c not in board_cards]
    out = np.zeros(211876, dtype=np.float32)
    f = 0
    for c3 in range(3, 49):
        g3 = loc_to_card[c3]
        b3 = ncr(g3, 4)
        for c2 in range(2, c3):
            g2 = loc_to_card[c2]
            b2 = b3 + ncr(g2, 3)
            for c1 in range(1, c2):
                g1 = loc_to_card[c1]
                b1 = b2 + ncr(g1, 2)
                for c0 in range(c1):
                    out[f] = r270k[b1 + loc_to_card[c0]]
                    f += 1
    return out, loc_to_card


def uncolex4_table(loc_to_card):
    combos = [None] * 211876
    f = 0
    for c3 in range(3, 49):
        for c2 in range(2, c3):
            for c1 in range(1, c2):
                for c0 in range(c1):
                    combos[f] = (loc_to_card[c0], loc_to_card[c1], loc_to_card[c2], loc_to_card[c3])
                    f += 1
    return combos


def add_unique_size(targets, target, min_t, max_inv, thresh, inv_p):
    t = min(max_inv, max(min_t, target))
    if max_inv - t <= (1.0 - thresh) * (max_inv - inv_p):
        t = max_inv
    for ex in targets:
        if abs(ex - t) < 0.05:
            return
    targets.append(t)


def build_flop_tree(pot, stack, sf, add_allin=False, thresh=0.67):
    nodes = []
    actions = []
    action_nodes = []
    node_edge_offset = []

    def make_node(ntype, player, parent, inv0, inv1, cur_pot):
        nid = len(nodes)
        aid = -1
        if ntype == "Action":
            aid = len(action_nodes)
            action_nodes.append(nid)
            node_edge_offset.append(0)
        nodes.append({
            "id": nid, "type": ntype, "player": player, "parent": parent,
            "inv": [inv0, inv1], "pot": cur_pot, "aid": aid,
            "action_offset": 0, "num_actions": 0,
        })
        return nid

    root = make_node("Action", 0, -1, 0.0, 0.0, pot)

    def build_rec(nid, opp_chk, facing_bet, r_done):
        nd = nodes[nid]
        p = nd["player"]
        opp = 1 - p
        inv0, inv1 = nd["inv"]
        inv_p, inv_o = (inv0, inv1) if p == 0 else (inv1, inv0)
        cur_pot = nd["pot"]
        local_acts = []

        if facing_bet:
            f_child = make_node("Fold", opp, nid, inv0, inv1, cur_pot)
            local_acts.append({"kind": "Fold", "label": "Fold", "amount": 0.0, "child": f_child, "color": "#475569"})

            to_call = inv_o - inv_p
            c_inv0, c_inv1 = (inv_o, inv1) if p == 0 else (inv0, inv_o)
            c_child = make_node("Showdown", 0, nid, c_inv0, c_inv1, pot + c_inv0 + c_inv1)
            local_acts.append({"kind": "Call", "label": f"Call {to_call:.1f}", "amount": to_call, "child": c_child, "color": "#16a34a"})

            if r_done < sf["max_raises"] and inv_o < stack - 1e-4:
                sizes = sf["oop_raises"] if p == 0 else sf["ip_raises"]
                pac = cur_pot + to_call
                min_r = min(stack, inv_o + to_call)
                ts = []
                for f in sizes:
                    add_unique_size(ts, inv_o + (f / 100.0) * pac, min_r, stack, thresh, inv_p)
                if add_allin:
                    add_unique_size(ts, stack, min_r, stack, thresh, inv_p)
                ts.sort()
                for t in ts:
                    r_inv0, r_inv1 = (t, inv1) if p == 0 else (inv0, t)
                    ch = make_node("Action", opp, nid, r_inv0, r_inv1, pot + r_inv0 + r_inv1)
                    is_ai = abs(t - stack) < 1e-3
                    pct = int(round(100.0 * (t - inv_o) / max(1e-3, pac)))
                    lbl = "All-In" if is_ai else f"Raise {pct}%"
                    col = "#991b1b" if is_ai else ("#dc2626" if pct >= 80 else "#ea580c")
                    local_acts.append({"kind": "AllIn" if is_ai else "Raise", "label": lbl, "amount": t - inv_p, "child": ch, "color": col})
        else:
            if opp_chk:
                ch = make_node("Showdown", 0, nid, inv0, inv1, cur_pot)
            else:
                ch = make_node("Action", opp, nid, inv0, inv1, cur_pot)
            local_acts.append({"kind": "Check", "label": "Check", "amount": 0.0, "child": ch, "color": "#2563eb"})

            if inv_p < stack - 1e-4:
                sizes = sf["oop_bets"] if p == 0 else sf["ip_bets"]
                ts = []
                for f in sizes:
                    add_unique_size(ts, inv_p + (f / 100.0) * cur_pot, inv_p + 1.0, stack, thresh, inv_p)
                if add_allin and sizes:
                    add_unique_size(ts, stack, inv_p + 1.0, stack, thresh, inv_p)
                ts.sort()
                for t in ts:
                    b_inv0, b_inv1 = (t, inv1) if p == 0 else (inv0, t)
                    ch = make_node("Action", opp, nid, b_inv0, b_inv1, pot + b_inv0 + b_inv1)
                    is_ai = abs(t - stack) < 1e-3
                    pct = int(round(100.0 * (t - inv_p) / max(1e-3, cur_pot)))
                    lbl = "All-In" if is_ai else f"Bet {pct}%"
                    col = "#991b1b" if is_ai else ("#dc2626" if pct >= 85 else ("#ea580c" if pct >= 45 else "#d97706"))
                    local_acts.append({"kind": "AllIn" if is_ai else "Bet", "label": lbl, "amount": t - inv_p, "child": ch, "color": col})

        nd["action_offset"] = len(actions)
        nd["num_actions"] = len(local_acts)
        actions.extend(local_acts)

        for a in local_acts:
            cn = nodes[a["child"]]
            if cn["type"] != "Action":
                continue
            if a["kind"] == "Check":
                build_rec(a["child"], True, False, r_done)
            else:
                build_rec(a["child"], False, True, r_done + 1)

    build_rec(root, False, False, 0)
    off = 0
    for aid, nid in enumerate(action_nodes):
        node_edge_offset[aid] = off
        off += nodes[nid]["num_actions"]
    return {"nodes": nodes, "actions": actions, "action_nodes": action_nodes, "node_edge_offset": node_edge_offset, "total_edges": off}


class TrainerState:
    def __init__(self, solved_dir, cfg_path):
        self.cfg = json.load(open(cfg_path))
        sf = self.cfg["streets"]["flop"] if "streets" in self.cfg else self.cfg["heuristics"]["monotone"]["flop"]
        self.tree = build_flop_tree(self.cfg["pot_bb"], self.cfg["stack_bb"], sf, self.cfg.get("add_allin", False), self.cfg.get("allin_threshold", 0.67))
        self.oop_270k = load_plorng(self.cfg["oop_range"])
        self.ip_270k = load_plorng(self.cfg["ip_range"])
        self.flops = []

        for jp in sorted(glob.glob(os.path.join(solved_dir, "flop_*.json"))):
            bp = jp.replace(".json", ".plostr")
            if not os.path.exists(bp):
                continue
            meta = json.load(open(jp))
            bstr = meta["board"]
            bcards = [parse_card(bstr[0:2]), parse_card(bstr[2:4]), parse_card(bstr[4:6])]
            oop_211k, loc_to_card = project_270k_to_211k(bcards, self.oop_270k)
            ip_211k, _ = project_270k_to_211k(bcards, self.ip_270k)
            with open(bp, "rb") as f:
                magic, edges, na = struct.unpack("<III", f.read(12))
                assert magic == 0x504C5354, f"Bad magic in {bp}"
                assert edges == self.tree["total_edges"], f"Tree edge mismatch: file={edges} vs tree={self.tree['total_edges']}"
                act_idx = np.frombuffer(f.read(na * 4), dtype=np.int32).copy()
                avg = np.frombuffer(f.read(edges * na * 4), dtype=np.float32).reshape(edges, na).copy()

            oop_act_w = oop_211k[act_idx]
            ip_act_w = ip_211k[act_idx]
            oop_nz = np.flatnonzero(oop_act_w > 1e-4)
            ip_nz = np.flatnonzero(ip_act_w > 1e-4)
            self.flops.append({
                "meta": meta, "board_str": bstr, "board_cards": bcards,
                "loc_to_card": loc_to_card, "combos": uncolex4_table(loc_to_card),
                "act_idx": act_idx, "avg": avg,
                "oop_w": oop_act_w, "ip_w": ip_act_w,
                "oop_nz": oop_nz, "oop_probs": oop_act_w[oop_nz] / oop_act_w[oop_nz].sum(),
                "ip_nz": ip_nz, "ip_probs": ip_act_w[ip_nz] / ip_act_w[ip_nz].sum(),
            })
        print(f"[PLO4 Trainer] Loaded {len(self.flops)} solved flops (edges={self.tree['total_edges']})", flush=True)

    def deal(self, hero_pos="random"):
        fl = random.choice(self.flops)
        hp = random.choice([0, 1]) if hero_pos == "random" else (0 if hero_pos == "oop" else 1)
        if hp == 0:
            k = int(np.random.choice(fl["oop_nz"], p=fl["oop_probs"]))
            # Pick a non-conflicting villain combo for realistic villain action sampling
            h_cards = set(fl["combos"][fl["act_idx"][k]])
            for _ in range(30):
                vk = int(np.random.choice(fl["ip_nz"], p=fl["ip_probs"]))
                if h_cards.isdisjoint(fl["combos"][fl["act_idx"][vk]]):
                    break
        else:
            k = int(np.random.choice(fl["ip_nz"], p=fl["ip_probs"]))
            h_cards = set(fl["combos"][fl["act_idx"][k]])
            for _ in range(30):
                vk = int(np.random.choice(fl["oop_nz"], p=fl["oop_probs"]))
                if h_cards.isdisjoint(fl["combos"][fl["act_idx"][vk]]):
                    break

        cards = sorted(fl["combos"][fl["act_idx"][k]], key=lambda c: (-(c >> 2), -(c & 3)))
        hand_cards = [card_to_str(c) for c in cards]
        board_cards = [fl["board_str"][0:2], fl["board_str"][2:4], fl["board_str"][4:6]]

        # Advance villain actions automatically until it's Hero's turn or terminal
        nid = 0
        history = []
        while self.tree["nodes"][nid]["type"] == "Action" and self.tree["nodes"][nid]["player"] != hp:
            nd = self.tree["nodes"][nid]
            off = self.tree["node_edge_offset"][nd["aid"]]
            probs = fl["avg"][off:off + nd["num_actions"], vk]
            ps = float(probs.sum())
            probs = probs / ps if ps > 1e-6 else np.ones(nd["num_actions"]) / nd["num_actions"]
            a_idx = int(np.random.choice(nd["num_actions"], p=probs))
            act = self.tree["actions"][nd["action_offset"] + a_idx]
            history.append({"player": "OOP (BB)" if nd["player"] == 0 else "IP (BTN)", "label": act["label"]})
            nid = act["child"]

        return self._pack_state(fl, hp, k, vk, hand_cards, board_cards, nid, history)

    def act(self, payload):
        fl = next(f for f in self.flops if f["board_str"] == payload["board_str"])
        hp = int(payload["hero_pos"])
        k = int(payload["hero_k"])
        vk = int(payload["villain_k"])
        nid = int(payload["node_id"])
        chosen_a = int(payload["action_idx"])
        rng = int(payload["rng"])
        history = list(payload["history"])

        nd = self.tree["nodes"][nid]
        off = self.tree["node_edge_offset"][nd["aid"]]
        probs = fl["avg"][off:off + nd["num_actions"], k]
        ps = float(probs.sum())
        probs = (probs / ps) if ps > 1e-6 else np.ones(nd["num_actions"]) / nd["num_actions"]
        acts = [self.tree["actions"][nd["action_offset"] + i] for i in range(nd["num_actions"])]

        # Single RNG 00..99 Passive -> Aggressive (index 0 is Fold/Check, ascending aggression)
        cum = 0.0
        rng_action_idx = len(acts) - 1
        for i, p in enumerate(probs):
            cum += float(p) * 100.0
            if rng < cum:
                rng_action_idx = i
                break

        chosen_act = acts[chosen_a]
        feedback = {
            "chosen": chosen_act["label"],
            "chosen_pct": round(float(probs[chosen_a]) * 100.0, 1),
            "rng": rng,
            "rng_target": acts[rng_action_idx]["label"],
            "rng_hit": (chosen_a == rng_action_idx),
            "actions": [
                {"label": acts[i]["label"], "pct": round(float(probs[i]) * 100.0, 1), "color": acts[i]["color"], "is_chosen": i == chosen_a, "is_rng": i == rng_action_idx}
                for i in range(len(acts))
            ],
        }

        history.append({"player": "HERO (" + ("OOP" if hp == 0 else "IP") + ")", "label": chosen_act["label"]})
        next_nid = chosen_act["child"]

        while self.tree["nodes"][next_nid]["type"] == "Action" and self.tree["nodes"][next_nid]["player"] != hp:
            vnd = self.tree["nodes"][next_nid]
            voff = self.tree["node_edge_offset"][vnd["aid"]]
            vprobs = fl["avg"][voff:voff + vnd["num_actions"], vk]
            vps = float(vprobs.sum())
            vprobs = vprobs / vps if vps > 1e-6 else np.ones(vnd["num_actions"]) / vnd["num_actions"]
            va = int(np.random.choice(vnd["num_actions"], p=vprobs))
            vact = self.tree["actions"][vnd["action_offset"] + va]
            history.append({"player": "Villain (" + ("OOP" if vnd["player"] == 0 else "IP") + ")", "label": vact["label"]})
            next_nid = vact["child"]

        out = self._pack_state(fl, hp, k, vk, payload["hand_cards"], payload["board_cards"], next_nid, history)
        out["feedback"] = feedback
        return out

    def _pack_state(self, fl, hp, k, vk, hand_cards, board_cards, nid, history):
        nd = self.tree["nodes"][nid]
        terminal = (nd["type"] != "Action")
        avail = []
        if not terminal:
            for i in range(nd["num_actions"]):
                a = self.tree["actions"][nd["action_offset"] + i]
                avail.append({"idx": i, "label": a["label"], "color": a["color"]})
        return {
            "board_str": fl["board_str"],
            "board_cards": board_cards,
            "hand_cards": hand_cards,
            "hero_pos": hp,
            "hero_label": "OOP (BB 3-Bettor)" if hp == 0 else "IP (BTN Caller)",
            "hero_k": k,
            "villain_k": vk,
            "node_id": nid,
            "pot": round(nd["pot"], 1),
            "eff_stack": round(self.cfg["stack_bb"] - nd["inv"][hp], 1),
            "terminal": terminal,
            "terminal_kind": nd["type"],
            "actions": avail,
            "history": history,
            "rng": random.randint(0, 99),
            "flops_loaded": len(self.flops),
        }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HU PLO4 100bb 3BP Trainer</title>
<style>
  :root { --bg:#0a0f18; --card:#121926; --card2:#1a2334; --border:#27344b; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --amber:#f59e0b; --red:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; justify-content:center; padding:24px; }
  .wrap { width:100%; max-width:860px; }
  .topbar { display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; flex-wrap:wrap; gap:10px; }
  .title { font-size:20px; font-weight:800; display:flex; align-items:center; gap:10px; }
  .pill { font-size:11px; padding:3px 9px; border-radius:999px; background:#1e293b; color:var(--accent); border:1px solid var(--border); font-family:monospace; }
  .controls { display:flex; gap:8px; align-items:center; }
  .seg { background:var(--card); border:1px solid var(--border); border-radius:7px; padding:3px; display:flex; gap:3px; }
  .seg button { background:transparent; border:none; color:var(--muted); padding:5px 10px; border-radius:5px; cursor:pointer; font-size:12px; font-weight:600; }
  .seg button.active { background:#0c4a6e; color:#e0f2fe; }
  .table { background:radial-gradient(ellipse at center, #143326 0%, #0d1f19 65%, #0a1412 100%); border:2px solid #1e3a2f; border-radius:22px; padding:26px; margin-bottom:14px; text-align:center; position:relative; }
  .pot-row { display:flex; justify-content:center; gap:18px; margin-bottom:18px; font-family:monospace; font-size:14px; color:#cbd5e1; }
  .pot-row b { color:#f8fafc; font-size:16px; }
  .cards { display:flex; justify-content:center; gap:10px; margin:14px 0; }
  .pcard { width:68px; height:94px; border-radius:10px; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:900; border:2px solid rgba(255,255,255,0.22); box-shadow:0 6px 18px rgba(0,0,0,0.45); user-select:none; }
  .pcard .rk { font-size:28px; line-height:1; }
  .pcard .st { font-size:24px; line-height:1; margin-top:2px; }
  .suit-s { background:linear-gradient(160deg,#273449,#0f172a); color:#f8fafc; }
  .suit-h { background:linear-gradient(160deg,#7f1d1d,#450a0a); color:#fecaca; }
  .suit-d { background:linear-gradient(160deg,#1d4ed8,#0c2d48); color:#bae6fd; }
  .suit-c { background:linear-gradient(160deg,#15803d,#052e16); color:#bbf7d0; }
  .hero-label { font-size:12px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.08em; margin-top:14px; font-weight:700; }
  .rng-box { position:absolute; top:16px; right:18px; background:#0f172a; border:1px solid var(--border); border-radius:10px; padding:8px 14px; text-align:center; }
  .rng-lbl { font-size:10px; color:var(--muted); font-family:monospace; text-transform:uppercase; }
  .rng-val { font-size:24px; font-weight:900; font-family:monospace; color:var(--amber); }
  .hist { display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-bottom:14px; min-height:24px; }
  .hchip { font-size:12px; background:#0f172a; border:1px solid var(--border); padding:3px 10px; border-radius:999px; font-family:monospace; color:#cbd5e1; }
  .act-bar { display:flex; justify-content:center; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
  .act-btn { border:none; border-radius:10px; padding:13px 22px; font-size:15px; font-weight:800; color:#fff; cursor:pointer; min-width:118px; transition:transform 0.08s, filter 0.1s; box-shadow:0 4px 12px rgba(0,0,0,0.35); }
  .act-btn:hover { filter:brightness(1.12); transform:translateY(-1px); }
  .act-btn:disabled { opacity:0.4; cursor:default; transform:none; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:12px; }
  .fb-hdr { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; font-size:14px; font-weight:700; }
  .strat-bar { display:flex; height:22px; border-radius:6px; overflow:hidden; margin-bottom:10px; background:#0f172a; }
  .fb-grid { display:flex; gap:10px; flex-wrap:wrap; font-family:monospace; font-size:12px; }
  .fb-item { background:var(--card2); border:1px solid var(--border); border-radius:6px; padding:6px 10px; }
  .fb-item.chosen { border-color:var(--accent); }
  .fb-item.rng { box-shadow:0 0 0 1px var(--amber) inset; }
  .stats { display:flex; gap:18px; font-family:monospace; font-size:12px; color:var(--muted); }
  .stats b { color:var(--text); }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="title">HU PLO4 100bb 3BP Trainer <span class="pill" id="flopCount">Monker 5k · H200</span></div>
    <div class="controls">
      <div class="seg">
        <button id="pos_random" class="active" onclick="setPos('random')">Both</button>
        <button id="pos_oop" onclick="setPos('oop')">OOP (BB 3B)</button>
        <button id="pos_ip" onclick="setPos('ip')">IP (BTN Call)</button>
      </div>
      <button class="act-btn" style="background:#334155;padding:8px 14px;min-width:auto;font-size:12px;" onclick="dealNew()">Next Hand [Space]</button>
    </div>
  </div>

  <div class="table">
    <div class="rng-box">
      <div class="rng-lbl">RNG (00-99)</div>
      <div class="rng-val" id="rngVal">--</div>
    </div>
    <div class="pot-row">
      <span>Pot: <b id="potVal">18.0bb</b></span>
      <span>Eff Stack: <b id="stackVal">91.0bb</b></span>
      <span id="heroPosBadge" class="pill">--</span>
    </div>
    <div class="hist" id="histRow"></div>
    <div style="font-size:11px;color:#6ee7b7;text-transform:uppercase;letter-spacing:0.1em;font-weight:700;">FLOP</div>
    <div class="cards" id="boardCards"></div>
    <div class="hero-label" id="heroLabel">YOUR 4-CARD HAND</div>
    <div class="cards" id="heroCards"></div>
  </div>

  <div class="act-bar" id="actBar"></div>

  <div class="panel" id="fbPanel" style="display:none;">
    <div class="fb-hdr" id="fbHdr"></div>
    <div class="strat-bar" id="stratBar"></div>
    <div class="fb-grid" id="fbGrid"></div>
  </div>

  <div class="panel" style="display:flex;justify-content:space-between;align-items:center;">
    <div class="stats" id="statsBar">Hands: <b>0</b> · Pure/Mixed OK (&gt;15%): <b>0%</b> · Exact RNG Hits: <b>0%</b></div>
    <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px;cursor:pointer;">
      <input type="checkbox" id="autoDeal" checked> Auto-deal next hand (1.4s)
    </label>
  </div>
</div>

<script>
const SYM = { s:"♠", h:"♥", d:"♦", c:"♣" };
let posMode = "random";
let cur = null;
let stats = { n: 0, ok: 0, rng: 0 };
let autoTimer = null;

function cardHTML(c) {
  return `<div class="pcard suit-${c[1]}"><div class="rk">${c[0]}</div><div class="st">${SYM[c[1]]}</div></div>`;
}
function setPos(m) {
  posMode = m;
  for (const k of ["random","oop","ip"]) document.getElementById("pos_"+k).classList.toggle("active", k===m);
  dealNew();
}

async function dealNew() {
  if (autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
  const r = await fetch(`/api/deal?pos=${posMode}`);
  cur = await r.json();
  renderState();
}

async function doAct(idx) {
  if (!cur || cur.terminal) return;
  const r = await fetch("/api/act", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      board_str: cur.board_str, board_cards: cur.board_cards, hand_cards: cur.hand_cards,
      hero_pos: cur.hero_pos, hero_k: cur.hero_k, villain_k: cur.villain_k,
      node_id: cur.node_id, action_idx: idx, rng: cur.rng, history: cur.history,
    }),
  });
  cur = await r.json();
  if (cur.feedback) {
    stats.n += 1;
    if (cur.feedback.chosen_pct >= 15.0 || cur.feedback.rng_hit) stats.ok += 1;
    if (cur.feedback.rng_hit) stats.rng += 1;
    renderFeedback(cur.feedback);
  }
  renderState();
  if (cur.terminal && document.getElementById("autoDeal").checked) {
    autoTimer = setTimeout(dealNew, 1400);
  }
}

function renderFeedback(fb) {
  document.getElementById("fbPanel").style.display = "block";
  const good = fb.rng_hit ? `<span style="color:var(--green);">EXACT RNG HIT!</span>` :
               (fb.chosen_pct >= 15 ? `<span style="color:var(--amber);">VALID MIX (${fb.chosen_pct}% · RNG ${String(fb.rng).padStart(2,'0')} -> ${fb.rng_target})</span>` :
                `<span style="color:var(--red);">MISTAKE (${fb.chosen_pct}% · RNG ${String(fb.rng).padStart(2,'0')} -> ${fb.rng_target})</span>`);
  document.getElementById("fbHdr").innerHTML = `<span>You chose <b>${fb.chosen}</b> (${fb.chosen_pct}%)</span>${good}`;
  document.getElementById("stratBar").innerHTML = fb.actions.filter(a=>a.pct>0.5).map(a =>
    `<div style="width:${a.pct}%;background:${a.color};display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;color:#fff;">${a.pct>=12 ? a.label+' '+a.pct+'%' : ''}</div>`
  ).join("");
  document.getElementById("fbGrid").innerHTML = fb.actions.map(a =>
    `<div class="fb-item ${a.is_chosen?'chosen':''} ${a.is_rng?'rng':''}"><span style="color:${a.color};font-weight:800;">●</span> ${a.label}: <b>${a.pct}%</b>${a.is_rng?' ★RNG':''}</div>`
  ).join("");
  document.getElementById("statsBar").innerHTML = `Decisions: <b>${stats.n}</b> · Valid (&ge;15%): <b>${(100*stats.ok/stats.n).toFixed(1)}%</b> · Exact RNG Hits: <b>${(100*stats.rng/stats.n).toFixed(1)}%</b>`;
}

function renderState() {
  document.getElementById("flopCount").textContent = `Monker 5k · ${cur.flops_loaded} H200 flops loaded`;
  document.getElementById("potVal").textContent = cur.pot.toFixed(1) + "bb";
  document.getElementById("stackVal").textContent = cur.eff_stack.toFixed(1) + "bb";
  document.getElementById("heroPosBadge").textContent = cur.hero_label;
  document.getElementById("rngVal").textContent = String(cur.rng).padStart(2, "0");
  document.getElementById("boardCards").innerHTML = cur.board_cards.map(cardHTML).join("");
  document.getElementById("heroCards").innerHTML = cur.hand_cards.map(cardHTML).join("");
  document.getElementById("histRow").innerHTML = cur.history.length
    ? cur.history.map(h => `<span class="hchip">${h.player}: <b>${h.label}</b></span>`).join("")
    : `<span class="hchip">Flop Root — Action on OOP (BB 3-Bettor)</span>`;

  const bar = document.getElementById("actBar");
  if (cur.terminal) {
    bar.innerHTML = `<button class="act-btn" style="background:#16a34a;" onclick="dealNew()">Flop Complete (${cur.terminal_kind}) — Deal Next [Space]</button>`;
  } else {
    bar.innerHTML = cur.actions.map((a, i) =>
      `<button class="act-btn" style="background:${a.color};" onclick="doAct(${a.idx})">[${i+1}] ${a.label}</button>`
    ).join("");
  }
}

document.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); dealNew(); }
  else if (cur && !cur.terminal && e.key >= "1" && e.key <= "9") {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < cur.actions.length) doAct(cur.actions[idx].idx);
  }
});

dealNew();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solved-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    state = TrainerState(args.solved_dir, args.config)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML.encode("utf-8"))
            elif self.path.startswith("/api/deal"):
                pos = "random"
                if "pos=oop" in self.path: pos = "oop"
                elif "pos=ip" in self.path: pos = "ip"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(state.deal(pos)).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/api/act":
                self.send_response(404)
                self.end_headers()
                return
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            res = state.act(payload)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))

    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[PLO4 Trainer] Live at {url}", flush=True)
    if not args.no_open:
        env = os.environ.copy()
        env.setdefault("DISPLAY", ":1")
        subprocess.Popen(["xdg-open", url], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
