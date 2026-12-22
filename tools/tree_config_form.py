#!/usr/bin/env python3
"""Standardized reusable web form for configuring NLHE / PLO solver trees with per-texture heuristics.

Usage:
  python3 tree_config_form.py --out /path/to/tree_config.json [--preset plo4_100bb_srp] [--port 8767]

Opens in the browser, waits for Submit, writes standardized JSON (schema_version=2) to --out, and exits 0.
"""
import argparse
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading

def make_streets(f_oop, f_ip, f_r, f_mr, f_nd, t_oop, t_ip, t_r, t_mr, t_nd, r_oop, r_ip, r_r, r_mr, r_nd):
    return {
        "flop":  {"oop_bets": f_oop, "ip_bets": f_ip, "oop_raises": f_r, "ip_raises": f_r, "max_raises": f_mr, "no_donk": f_nd},
        "turn":  {"oop_bets": t_oop, "ip_bets": t_ip, "oop_raises": t_r, "ip_raises": t_r, "max_raises": t_mr, "no_donk": t_nd},
        "river": {"oop_bets": r_oop, "ip_bets": r_ip, "oop_raises": r_r, "ip_raises": r_r, "max_raises": r_mr, "no_donk": r_nd},
    }

PRESETS = {
    "plo4_100bb_srp": {
        "run_label": "plo4_100bb_srp_monker5k_50f",
        "game": "PLO4",
        "pot_bb": 6.0,
        "stack_bb": 97.0,
        "rake_pct": 0.0,
        "rake_cap_bb": 0.0,
        "num_flops": 50,
        "max_rivers": 120,
        "iters": 150,
        "allin_threshold": 0.67,
        "add_allin": False,
        "oop_range": "/home/jneuv/monker_5k_plo4_ranges/SRP_oop_bb.plorng",
        "ip_range": "/home/jneuv/monker_5k_plo4_ranges/SRP_ip_btn.plorng",
        "use_heuristics": True,
        "heuristics": {
            "monotone":     make_streets([33, 50], [33, 50], [100], 2, True,  [33, 50], [33, 50], [100], 2, True,  [50, 100], [50, 100], [100], 2, True),
            "paired":       make_streets([33, 100], [33, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "straight_tt":  make_streets([50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "straight_rb":  make_streets([50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "broadway":     make_streets([33, 100], [33, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "ace_high_dry": make_streets([33, 100], [33, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "mid_low_tt":   make_streets([50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "mid_low_rb":   make_streets([33, 100], [33, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
        },
        "cloud": {"provider": "vast_ai", "mode": "spot", "gpu_preference": "4x_h200_140gb_spot", "s3_prefix": "poker_solves/plo4_100bb_srp_monker5k_50f"},
    },
    "plo4_100bb_4bp": {
        "run_label": "plo4_100bb_4bp_monker5k_50f",
        "game": "PLO4",
        "pot_bb": 54.0,
        "stack_bb": 73.0,
        "rake_pct": 0.0,
        "rake_cap_bb": 0.0,
        "num_flops": 50,
        "max_rivers": 200,
        "iters": 150,
        "allin_threshold": 0.67,
        "add_allin": False,
        "use_heuristics": False,
        "oop_range": "/home/jneuv/monker_5k_plo4_ranges/4BP_oop_bb.plorng",
        "ip_range": "/home/jneuv/monker_5k_plo4_ranges/4BP_ip_btn.plorng",
        "use_heuristics": True,
        "heuristics": {
            "monotone":     make_streets([25, 33, 50], [25, 33, 50], [50, 100], 3, True, [33, 50, 100], [33, 50, 100], [100], 2, True, [33, 50, 100], [33, 50, 100], [100], 2, True),
            "paired":       make_streets([25, 33, 100], [25, 33, 100], [50, 100], 3, True, [33, 50, 100], [33, 50, 100], [100], 2, True, [33, 50, 100], [33, 50, 100], [100], 2, True),
            "straight_tt":  make_streets([33, 50, 100], [33, 50, 100], [50, 100], 3, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "straight_rb":  make_streets([33, 50, 100], [33, 50, 100], [50, 100], 3, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "broadway":     make_streets([25, 33, 100], [25, 33, 100], [50, 100], 3, True, [33, 50, 100], [33, 50, 100], [100], 2, True, [33, 50, 100], [33, 50, 100], [100], 2, True),
            "ace_high_dry": make_streets([25, 33, 100], [25, 33, 100], [50, 100], 3, True, [33, 50, 100], [33, 50, 100], [100], 2, True, [33, 50, 100], [33, 50, 100], [100], 2, True),
            "mid_low_tt":   make_streets([33, 50, 100], [33, 50, 100], [50, 100], 3, True, [50, 100], [50, 100], [100], 2, True, [50, 100], [50, 100], [100], 2, True),
            "mid_low_rb":   make_streets([25, 33, 100], [25, 33, 100], [50, 100], 3, True, [33, 50, 100], [33, 50, 100], [100], 2, True, [33, 50, 100], [33, 50, 100], [100], 2, True),
        },
        "cloud": {"provider": "vast_ai", "mode": "spot", "gpu_preference": "4x_h200_140gb_spot", "s3_prefix": "poker_solves/plo4_100bb_4bp_monker5k_50f"},
    },
    "plo4_100bb_3bp_monker5k": {
        "run_label": "plo4_100bb_3bp_monker5k_50f",
        "game": "PLO4",
        "pot_bb": 18.0,
        "stack_bb": 91.0,
        "rake_pct": 0.0,
        "rake_cap_bb": 0.0,
        "num_flops": 50,
        "max_rivers": 120,
        "iters": 150,
        "allin_threshold": 0.67,
        "add_allin": False,
        "oop_range": "/home/jneuv/monker_5k_plo4_ranges/3BP_oop_bb.plorng",
        "ip_range": "/home/jneuv/monker_5k_plo4_ranges/3BP_ip_btn.plorng",
        "use_heuristics": True,
        "heuristics": {
            "monotone":     make_streets([33, 50], [33, 50], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "paired":       make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "straight_tt":  make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "straight_rb":  make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "broadway":     make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "ace_high_dry": make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "mid_low_tt":   make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
            "mid_low_rb":   make_streets([33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [33, 50, 100], [41, 100], 3, False, [33, 50, 100], [50, 100], [100], 3, False),
        },
        "cloud": {"provider": "vast_ai", "mode": "spot", "gpu_preference": "4x_h200_140gb_spot", "s3_prefix": "poker_solves/plo4_100bb_3bp_monker5k_50f"},
    },
}

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Solver Tree Configurator (Per-Texture Heuristics)</title>
<style>
  :root {
    --bg: #0b0f17; --card: #131a26; --card2: #1a2333; --border: #263248;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 22px; }
  .wrap { max-width: 1020px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 11px; padding: 3px 8px; border-radius: 999px; background: #1e293b; color: var(--accent); border: 1px solid var(--border); font-family: monospace; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
  input[type="text"], input[type="number"], select {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font-size: 13px; font-family: ui-monospace, SFMono-Regular, monospace;
  }
  input:focus, select:focus { outline: none; border-color: var(--accent); }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
  .chip {
    font-size: 11px; padding: 3px 7px; border-radius: 5px; border: 1px solid var(--border);
    background: var(--card2); color: var(--muted); cursor: pointer; user-select: none; font-family: monospace;
  }
  .chip.active { background: #0c4a6e; color: #e0f2fe; border-color: var(--accent); }
  .street-box { background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin-bottom: 10px; }
  .street-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }
  .street-title { font-weight: 700; font-size: 14px; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
  .preset-btn, .util-btn { background: var(--card2); border: 1.5px solid var(--border); color: var(--text); padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; transition: border-color 0.12s, background 0.12s; }
  .preset-btn:hover, .util-btn:hover { border-color: var(--accent); }
  .preset-btn.active { border-color: var(--accent); background: #0f2238; color: #e0f2fe; font-weight: 700; }
  .save-msg { font-size: 11px; color: var(--green); font-family: monospace; }
  .row-check { display: flex; align-items: center; gap: 8px; margin-top: 22px; font-size: 13px; }
  .row-check input { width: 16px; height: 16px; }
  .warn { color: var(--amber); font-size: 12px; margin-top: 6px; display: none; }
  .summary-bar { display: flex; gap: 18px; align-items: center; flex-wrap: wrap; font-family: monospace; font-size: 12px; color: var(--muted); }
  .summary-bar b { color: var(--text); }
  .actions { display: flex; justify-content: flex-end; gap: 12px; margin-top: 14px; }
  button.submit {
    background: var(--green); color: #052e16; border: none; border-radius: 8px;
    padding: 12px 26px; font-size: 14px; font-weight: 700; cursor: pointer;
  }
  button.submit:hover { filter: brightness(1.08); }
  .done-box { text-align: center; padding: 50px 20px; }
  .done-box h1 { justify-content: center; color: var(--green); }
  pre { text-align: left; background: var(--card); border: 1px solid var(--border); padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; max-height: 520px; }

  /* Heuristic visual cards + suit badges */
  .heur-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
  .heur-tab {
    background: var(--bg); border: 1.5px solid var(--border); border-radius: 8px; padding: 9px 10px;
    cursor: pointer; transition: border-color 0.12s, background 0.12s;
  }
  .heur-tab:hover { border-color: #475569; }
  .heur-tab.active { border-color: var(--accent); background: #0f2238; }
  .heur-name { font-size: 12px; font-weight: 700; margin-bottom: 5px; display: flex; justify-content: space-between; align-items: center; }
  .board-cards { display: flex; gap: 4px; margin-bottom: 6px; }
  .pcard {
    display: inline-flex; align-items: center; justify-content: center;
    padding: 2px 5px; border-radius: 4px; font-family: ui-monospace, monospace;
    font-size: 12px; font-weight: 800; line-height: 1.1; border: 1px solid rgba(255,255,255,0.14);
  }
  .suit-s { background: #1e293b; color: #f8fafc; }
  .suit-h { background: #450a0a; color: #fca5a5; }
  .suit-d { background: #0c2d48; color: #7dd3fc; }
  .suit-c { background: #052e16; color: #86efac; }
  .heur-vram { font-size: 11px; font-family: monospace; }
  .heur-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
</style>
</head>
<body>
<div class="wrap" id="app">
  <h1>Solver Tree Configurator <span class="badge">schema v2 · per-texture</span></h1>
  <div class="sub">Configure Flop, Turn, and River betting/raising independently for each board texture heuristic, with live H200 VRAM estimates.</div>

  <div class="presets">
    <span style="font-size:12px;color:var(--muted);align-self:center;">Presets:</span>
    <button type="button" class="preset-btn" id="pbtn_plo4_100bb_srp" onclick="loadPreset('plo4_100bb_srp')">PLO4 100bb SRP (Monker 5k)</button>
    <button type="button" class="preset-btn" id="pbtn_plo4_100bb_4bp" onclick="loadPreset('plo4_100bb_4bp')">PLO4 100bb 4BP (Monker 5k)</button>
    <button type="button" class="preset-btn" id="pbtn_plo4_100bb_3bp_monker5k" onclick="loadPreset('plo4_100bb_3bp_monker5k')">PLO4 100bb 3BP (Monker 5k)</button>
    <span style="flex:1;"></span>
    <button type="button" class="util-btn" onclick="saveCurrentPreset()" style="border-color:var(--green);color:var(--green);">Save to Preset</button>
    <button type="button" class="util-btn" onclick="resetCurrentPreset()">Reset Preset</button>
    <span class="save-msg" id="saveMsg"></span>
  </div>

  <form id="cfgForm" onsubmit="submitForm(event)">
    <div class="card">
      <h2>1. Game & Pot Setup <span id="sprBadge" class="badge">SPR 16.17</span></h2>
      <div class="grid">
        <div>
          <label>Game</label>
          <select id="game" onchange="onGameChange()">
            <option value="PLO4">PLO4 (Pot-Limit)</option>
            <option value="NLHE">NLHE (No-Limit)</option>
          </select>
        </div>
        <div>
          <label>Run Label</label>
          <input type="text" id="run_label" required>
        </div>
        <div>
          <label>Starting Pot (bb)</label>
          <input type="number" step="0.5" id="pot_bb" oninput="updateAllVram()" required>
        </div>
        <div>
          <label>Effective Stack (bb)</label>
          <input type="number" step="0.5" id="stack_bb" oninput="updateAllVram()" required>
        </div>
      </div>
      <div class="grid" style="margin-top:12px;">
        <div>
          <label>Flops to Solve</label>
          <input type="number" id="num_flops" min="1" max="1755" oninput="updateAllVram()" required>
        </div>
        <div>
          <label>Max Rivers / Flop (PLO)</label>
          <input type="number" id="max_rivers" min="48" max="600" oninput="updateAllVram()" required>
        </div>
        <div>
          <label>DCFR Iterations</label>
          <input type="number" id="iters" min="20" max="5000" required>
        </div>
        <div>
          <label>All-in Snap Threshold</label>
          <input type="number" step="0.01" id="allin_threshold" min="0.1" max="1.0" required>
        </div>
      </div>
      <div class="grid" style="margin-top:12px;">
        <div>
          <label>Rake %</label>
          <input type="number" step="0.1" id="rake_pct" required>
        </div>
        <div>
          <label>Rake Cap (bb)</label>
          <input type="number" step="0.1" id="rake_cap_bb" required>
        </div>
        <div class="row-check">
          <input type="checkbox" id="add_allin" onchange="updateAllVram()">
          <label for="add_allin" style="margin:0;text-transform:none;font-size:12px;color:var(--text);">Allow Over-Pot All-In (NLHE only)</label>
        </div>
      </div>
      <div class="grid2" style="margin-top:12px;">
        <div>
          <label>OOP Range File</label>
          <input type="text" id="oop_range">
        </div>
        <div>
          <label>IP Range File</label>
          <input type="text" id="ip_range">
        </div>
      </div>
    </div>

    <div class="card">
      <h2>
        2. Per-Street Betting &amp; Raising Scheme
        <label style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer;color:var(--text);text-transform:none;font-size:12px;">
          <input type="checkbox" id="use_heuristics" onchange="toggleUseHeuristics()" style="width:15px;height:15px;">
          Enable Per-Texture Heuristics (uncheck to use one unified tree for all flops)
        </label>
      </h2>

      <div id="heurSection">
        <div class="heur-grid" id="heurGrid"></div>

        <div class="heur-toolbar">
          <div style="display:flex;align-items:center;gap:10px;flex:1;min-width:260px;">
            <label style="margin:0;white-space:nowrap;">Editing Heuristic:</label>
            <select id="heurSelect" onchange="selectHeuristic(this.value)" style="max-width:340px;"></select>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
            <select id="copyFromSelect" style="width:175px;padding:5px 8px;font-size:12px;"></select>
            <button type="button" class="util-btn" onclick="copyFromHeuristic()">Copy From → Current</button>
            <button type="button" class="util-btn" onclick="copyTurnRiverToAll()">Copy T/R → All</button>
            <button type="button" class="util-btn" onclick="copyAllStreetsToAll()">Copy All 3 → All</button>
          </div>
        </div>
      </div>

      <div id="streetsContainer"></div>
      <div id="ploWarn" class="warn">Warning: PLO is strict Pot-Limit — sizes above 100% pot will be clamped to 100% pot by the solver.</div>
    </div>

    <div class="card">
      <h2>3. Cloud Execution</h2>
      <div class="grid3">
        <div>
          <label>Instance Mode</label>
          <select id="cloud_mode">
            <option value="spot">Spot / Interruptible (Cheapest)</option>
            <option value="on-demand">On-Demand</option>
          </select>
        </div>
        <div>
          <label>GPU Tier</label>
          <select id="gpu_preference">
            <option value="4x_h200_140gb_spot">4x H200 NVL 140GB Spot (~$2.21/hr)</option>
            <option value="auto_8x_80gb_or_96gb">Auto: 8x A100 80GB / 8x RTX PRO 6000 96GB</option>
            <option value="auto_8x_48gb_or_80gb">Auto: 8x L40S 48GB / 8x A100 80GB</option>
          </select>
        </div>
        <div>
          <label>Hetzner S3 Sync Prefix</label>
          <input type="text" id="s3_prefix">
        </div>
      </div>
    </div>

    <div class="card">
      <div class="summary-bar" id="summaryBar"></div>
      <div class="actions">
        <button type="submit" class="submit">Submit Per-Texture Tree Config</button>
      </div>
    </div>
  </form>
</div>

<script>
const DEFAULT_PRESETS = __DEFAULT_PRESETS_JSON__;
const PRESETS = __PRESETS_JSON__;
const INITIAL_PRESET = "__INITIAL_PRESET__";
const CHIP_SIZES_PLO = [25, 33, 50, 66, 75, 100];
const CHIP_SIZES_NLHE = [25, 33, 50, 66, 75, 100, 150, 200];

const HEUR_DEFS = [
  { key: "monotone",     name: "Monotone",          cards: ["As","7s","3s"], desc: "3 cards same suit (flush possible)" },
  { key: "paired",       name: "Paired",            cards: ["As","Ah","8c"], desc: "Pair or trips on board" },
  { key: "straight_tt",  name: "Straight (2-Tone)", cards: ["9s","8s","6d"], desc: "Flop straight possible + flush draw" },
  { key: "straight_rb",  name: "Straight (Rainbow)",cards: ["Js","Td","8h"], desc: "Flop straight possible, rainbow" },
  { key: "broadway",     name: "Two+ Broadways",    cards: ["As","Kd","7c"], desc: "2+ T+ cards, unpaired, no flop straight" },
  { key: "ace_high_dry", name: "Ace-High Dry",      cards: ["As","9c","4h"], desc: "Ace-high + 2 low/mid, disconnected" },
  { key: "mid_low_tt",   name: "Two-Tone Mid/Low",  cards: ["8s","6s","4c"], desc: "Two-tone unpaired, no flop straight" },
  { key: "mid_low_rb",   name: "Rainbow Dry",       cards: ["Ks","7h","2d"], desc: "Rainbow unpaired, disconnected" },
];

let stateHeuristics = {};
let activeHeur = "monotone";
let activePreset = INITIAL_PRESET;

function renderCardHTML(c) {
  const r = c[0], s = c[1];
  const sym = { s: "♠", h: "♥", d: "♦", c: "♣" }[s];
  return `<span class="pcard suit-${s}">${r}${sym}</span>`;
}
function fmtBoardText(cards) {
  const sym = { s: "♠", h: "♥", d: "♦", c: "♣" };
  return cards.map(c => c[0] + sym[c[1]]).join(" ");
}
function parseSizes(str) {
  return (str || "").split(",").map(s => parseFloat(s.trim())).filter(v => !isNaN(v) && v > 0);
}
function fmtSizes(arr) { return (arr || []).join(", "); }
function deepCopy(x) { return JSON.parse(JSON.stringify(x)); }

function saveActiveStreetsToState() {
  if (!document.getElementById("flop_ip_bets")) return;
  const sts = {};
  for (const st of ["flop", "turn", "river"]) {
    sts[st] = {
      no_donk: document.getElementById(`${st}_no_donk`).checked,
      oop_bets: parseSizes(document.getElementById(`${st}_oop_bets`).value),
      ip_bets: parseSizes(document.getElementById(`${st}_ip_bets`).value),
      oop_raises: parseSizes(document.getElementById(`${st}_oop_raises`).value),
      ip_raises: parseSizes(document.getElementById(`${st}_ip_raises`).value),
      max_raises: parseInt(document.getElementById(`${st}_max_raises`).value, 10),
    };
  }
  stateHeuristics[activeHeur] = sts;
}

function renderHeuristicTabs() {
  const grid = document.getElementById("heurGrid");
  const sel = document.getElementById("heurSelect");
  const csel = document.getElementById("copyFromSelect");
  grid.innerHTML = "";
  sel.innerHTML = "";
  csel.innerHTML = "";
  for (const h of HEUR_DEFS) {
    const opt = document.createElement("option");
    opt.value = h.key;
    opt.textContent = `${h.name} (${fmtBoardText(h.cards)}) — ${h.desc}`;
    if (h.key === activeHeur) opt.selected = true;
    sel.appendChild(opt);

    const opt2 = document.createElement("option");
    opt2.value = h.key;
    opt2.textContent = `From: ${h.name}`;
    csel.appendChild(opt2);

    const card = document.createElement("div");
    card.className = "heur-tab" + (h.key === activeHeur ? " active" : "");
    card.id = "htab_" + h.key;
    card.onclick = () => selectHeuristic(h.key);
    card.innerHTML = `
      <div class="heur-name"><span>${h.name}</span></div>
      <div class="board-cards">${h.cards.map(renderCardHTML).join("")}</div>
      <div class="heur-vram" id="hvram_${h.key}">~0 GB</div>
    `;
    grid.appendChild(card);
  }
}

function selectHeuristic(key) {
  saveActiveStreetsToState();
  activeHeur = key;
  document.getElementById("heurSelect").value = key;
  for (const h of HEUR_DEFS) {
    const el = document.getElementById("htab_" + h.key);
    if (el) el.classList.toggle("active", h.key === activeHeur);
  }
  renderActiveStreets();
  updateAllVram();
}

function renderActiveStreets() {
  const streets = stateHeuristics[activeHeur];
  const game = document.getElementById("game").value;
  const chipList = game === "PLO4" ? CHIP_SIZES_PLO : CHIP_SIZES_NLHE;
  const container = document.getElementById("streetsContainer");
  container.innerHTML = "";
  for (const st of ["flop", "turn", "river"]) {
    const s = streets[st];
    const noDonk = !!s.no_donk;
    const isFlopNoDonk = (st === "flop" && noDonk);
    const box = document.createElement("div");
    box.className = "street-box";
    box.innerHTML = `
      <div class="street-hdr">
        <div style="display:flex;align-items:center;gap:14px;">
          <span class="street-title">${st.toUpperCase()}</span>
          <label style="display:flex;align-items:center;gap:5px;margin:0;cursor:pointer;color:var(--text);text-transform:none;font-size:12px;" title="Prevents OOP donking when IP had the betting lead on the previous street (OOP still bets after Check-Check or after OOP check-raised)">
            <input type="checkbox" id="${st}_no_donk" ${noDonk?"checked":""} onchange="onStreetEdit('${st}')" style="width:14px;height:14px;">
            Disable Donk (still allows OOP probe / c-bet with lead)
          </label>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <label style="margin:0;">Max Raises:</label>
          <select id="${st}_max_raises" style="width:190px;padding:4px 8px;" onchange="onStreetEdit('${st}')">
            <option value="0" ${s.max_raises==0?"selected":""}>0 (Bet/Call only)</option>
            <option value="2" ${s.max_raises==2?"selected":""}>2 (Bet -> Raise)</option>
            <option value="3" ${s.max_raises==3?"selected":""}>3 (Bet -> Raise -> 3-Bet)</option>
            <option value="4" ${s.max_raises==4?"selected":""}>4 (Bet -> Raise -> 3B -> 4B)</option>
          </select>
        </div>
      </div>
      <div class="grid2">
        <div id="wrap_${st}_oop_bets" style="opacity:${isFlopNoDonk?"0.45":"1"};">
          <label>OOP Bet Sizes (% pot)${st!=="flop"?" (Probe / w/ Lead)":""}</label>
          <input type="text" id="${st}_oop_bets" value="${fmtSizes(s.oop_bets)}" oninput="syncChips('${st}_oop_bets');onStreetEdit('${st}')">
          <div class="chips" id="chips_${st}_oop_bets">${chipList.map(v=>`<span class="chip" onclick="toggleChip('${st}_oop_bets',${v})">${v}%</span>`).join("")}</div>
        </div>
        <div>
          <label>IP Bet Sizes (% pot)</label>
          <input type="text" id="${st}_ip_bets" value="${fmtSizes(s.ip_bets)}" oninput="syncChips('${st}_ip_bets');onStreetEdit('${st}')">
          <div class="chips" id="chips_${st}_ip_bets">${chipList.map(v=>`<span class="chip" onclick="toggleChip('${st}_ip_bets',${v})">${v}%</span>`).join("")}</div>
        </div>
      </div>
      <div class="grid2" style="margin-top:10px;">
        <div>
          <label>OOP Raise Sizes (% pot)</label>
          <input type="text" id="${st}_oop_raises" value="${fmtSizes(s.oop_raises)}" oninput="syncChips('${st}_oop_raises');onStreetEdit('${st}')">
          <div class="chips" id="chips_${st}_oop_raises">${chipList.map(v=>`<span class="chip" onclick="toggleChip('${st}_oop_raises',${v})">${v}%</span>`).join("")}</div>
        </div>
        <div>
          <label>IP Raise Sizes (% pot)</label>
          <input type="text" id="${st}_ip_raises" value="${fmtSizes(s.ip_raises)}" oninput="syncChips('${st}_ip_raises');onStreetEdit('${st}')">
          <div class="chips" id="chips_${st}_ip_raises">${chipList.map(v=>`<span class="chip" onclick="toggleChip('${st}_ip_raises',${v})">${v}%</span>`).join("")}</div>
        </div>
      </div>
    `;
    container.appendChild(box);
    for (const fld of ["oop_bets", "ip_bets", "oop_raises", "ip_raises"]) syncChips(`${st}_${fld}`);
  }
}

function onStreetEdit(st) {
  if (st === "flop") {
    const nd = document.getElementById("flop_no_donk").checked;
    document.getElementById("wrap_flop_oop_bets").style.opacity = nd ? "0.45" : "1";
  }
  saveActiveStreetsToState();
  updateAllVram();
}

function syncChips(inputId) {
  const vals = new Set(parseSizes(document.getElementById(inputId).value));
  const holder = document.getElementById("chips_" + inputId);
  if (!holder) return;
  for (const el of holder.children) {
    el.classList.toggle("active", vals.has(parseFloat(el.textContent)));
  }
}

function toggleChip(inputId, val) {
  const inp = document.getElementById(inputId);
  const vals = parseSizes(inp.value);
  const idx = vals.indexOf(val);
  if (idx >= 0) vals.splice(idx, 1);
  else { vals.push(val); vals.sort((a,b)=>a-b); }
  inp.value = fmtSizes(vals);
  syncChips(inputId);
  onStreetEdit(inputId.split("_")[0]);
}

function copyFromHeuristic() {
  saveActiveStreetsToState();
  const srcKey = document.getElementById("copyFromSelect").value;
  if (!srcKey || srcKey === activeHeur) return;
  stateHeuristics[activeHeur] = deepCopy(stateHeuristics[srcKey]);
  renderActiveStreets();
  updateAllVram();
}

function copyTurnRiverToAll() {
  saveActiveStreetsToState();
  const src = stateHeuristics[activeHeur];
  for (const h of HEUR_DEFS) {
    stateHeuristics[h.key].turn = deepCopy(src.turn);
    stateHeuristics[h.key].river = deepCopy(src.river);
  }
  updateAllVram();
}

function copyAllStreetsToAll() {
  saveActiveStreetsToState();
  const src = stateHeuristics[activeHeur];
  for (const h of HEUR_DEFS) stateHeuristics[h.key] = deepCopy(src);
  updateAllVram();
}

function addUniqueSize(targets, target, minT, maxInv, thresh, invP) {
  let t = Math.min(maxInv, Math.max(minT, target));
  if (maxInv - t <= (1.0 - thresh) * (maxInv - invP)) t = maxInv;
  for (const ex of targets) if (Math.abs(ex - t) < 0.05) return;
  targets.push(t);
}

function buildStreetTree(pot, stack, st, addAllin, thresh, ipHasLead) {
  const showdowns = [];
  let edges = 0;
  const oopBets = (st.no_donk && ipHasLead) ? [] : st.oop_bets;
  function rec(p, inv0, inv1, oppChk, facingBet, rDone, lastAgg) {
    const curPot = pot + inv0 + inv1;
    const invP = p === 0 ? inv0 : inv1;
    const invO = p === 0 ? inv1 : inv0;
    if (facingBet) {
      edges += 2;
      showdowns.push([pot + invO * 2, invO, lastAgg === 1]);
      if (rDone < st.max_raises && invO < stack - 1e-3) {
        const sizes = p === 0 ? st.oop_raises : st.ip_raises;
        const toCall = invO - invP;
        const pac = curPot + toCall;
        const minR = Math.min(stack, invO + toCall);
        const ts = [];
        for (const f of sizes) addUniqueSize(ts, invO + (f / 100) * pac, minR, stack, thresh, invP);
        if (addAllin) addUniqueSize(ts, stack, minR, stack, thresh, invP);
        ts.sort((a, b) => a - b);
        for (const t of ts) {
          edges += 1;
          if (p === 0) rec(1, t, inv1, false, true, rDone + 1, 0);
          else rec(0, inv0, t, false, true, rDone + 1, 1);
        }
      }
    } else {
      edges += 1;
      if (oppChk) showdowns.push([curPot, inv0, false]);
      else rec(1 - p, inv0, inv1, true, false, rDone, lastAgg);
      if (invP < stack - 1e-3) {
        const sizes = p === 0 ? oopBets : st.ip_bets;
        const ts = [];
        for (const f of sizes) addUniqueSize(ts, invP + (f / 100) * curPot, invP + 1.0, stack, thresh, invP);
        if (addAllin && sizes.length > 0) addUniqueSize(ts, stack, invP + 1.0, stack, thresh, invP);
        ts.sort((a, b) => a - b);
        for (const t of ts) {
          edges += 1;
          if (p === 0) rec(1, t, inv1, false, true, rDone + 1, 0);
          else rec(0, inv0, t, false, true, rDone + 1, 1);
        }
      }
    }
  }
  rec(0, 0, 0, false, false, 0, -1);
  return { showdowns, edges };
}

function calcVram(c, streets) {
  const ipPreflopLead = (c.pot_bb <= 10 || c.pot_bb >= 40);
  const fRes = buildStreetTree(c.pot_bb, c.stack_bb, streets.flop, c.add_allin, c.allin_threshold, ipPreflopLead);
  let totTEdges = 0, totRSubs = 0, totREdges = 0;
  for (const [fpot, finv, fIpLead] of fRes.showdowns) {
    const rem = Math.max(0, c.stack_bb - finv);
    if (rem < 1e-3) { totRSubs += 1; continue; }
    const tRes = buildStreetTree(fpot, rem, streets.turn, c.add_allin, c.allin_threshold, fIpLead);
    totTEdges += tRes.edges;
    for (const [tpot, tinv, tIpLead] of tRes.showdowns) {
      const rem2 = Math.max(0, rem - tinv);
      totRSubs += 1;
      if (rem2 < 1e-3) continue;
      const rRes = buildStreetTree(tpot, rem2, streets.river, c.add_allin, c.allin_threshold, tIpLead);
      totREdges += rRes.edges;
    }
  }
  let vramGb = 0;
  if (c.game === "PLO4") {
    const activeScale = c.pot_bb <= 10 ? 1.15 : (c.pot_bb >= 40 ? 0.35 : 1.0);
    const turnGb = totTEdges * 40 * 135000 * activeScale * 4 / (1024 ** 3);
    const rivGb = totREdges * c.max_rivers * 125000 * activeScale * 4 / (1024 ** 3);
    vramGb = turnGb + rivGb + 8.0 * activeScale;
  } else {
    const turnGb = totTEdges * 49 * 1000 * 6 / (1024 ** 3);
    const rivGb = totREdges * 48 * 1000 * 6 / (1024 ** 3);
    vramGb = turnGb + rivGb + 1.0;
  }
  return { fCh: fRes.showdowns.length, totRSubs, totREdges, vramGb };
}

function toggleUseHeuristics() {
  const en = document.getElementById("use_heuristics").checked;
  document.getElementById("heurSection").style.display = en ? "block" : "none";
  updateAllVram();
}

function collectMeta() {
  const useH = document.getElementById("use_heuristics").checked;
  return {
    schema_version: 2,
    run_label: document.getElementById("run_label").value.trim(),
    game: document.getElementById("game").value,
    pot_bb: parseFloat(document.getElementById("pot_bb").value),
    stack_bb: parseFloat(document.getElementById("stack_bb").value),
    rake_pct: parseFloat(document.getElementById("rake_pct").value),
    rake_cap_bb: parseFloat(document.getElementById("rake_cap_bb").value),
    num_flops: parseInt(document.getElementById("num_flops").value, 10),
    max_rivers: parseInt(document.getElementById("max_rivers").value, 10),
    iters: parseInt(document.getElementById("iters").value, 10),
    allin_threshold: parseFloat(document.getElementById("allin_threshold").value),
    add_allin: document.getElementById("add_allin").checked,
    use_heuristics: useH,
    oop_range: document.getElementById("oop_range").value.trim(),
    ip_range: document.getElementById("ip_range").value.trim(),
    streets: deepCopy(stateHeuristics[activeHeur]),
    heuristics: deepCopy(stateHeuristics),
    cloud: {
      provider: "vast_ai",
      mode: document.getElementById("cloud_mode").value,
      gpu_preference: document.getElementById("gpu_preference").value,
      s3_prefix: document.getElementById("s3_prefix").value.trim(),
    },
  };
}

function updateAllVram() {
  const c = collectMeta();
  const spr = c.pot_bb > 0 ? (c.stack_bb / c.pot_bb).toFixed(2) : "0";
  document.getElementById("sprBadge").textContent = "SPR " + spr;

  let hasOverPot = false;
  let worst = { fCh: 0, totRSubs: 0, totREdges: 0, vramGb: 0, name: "Unified Tree" };
  const checkKeys = c.use_heuristics ? HEUR_DEFS : [{ key: activeHeur, name: "Unified Tree" }];
  for (const h of checkKeys) {
    const sts = stateHeuristics[h.key];
    if (c.game === "PLO4") {
      for (const st of ["flop", "turn", "river"]) {
        for (const k of ["oop_bets", "ip_bets", "oop_raises", "ip_raises"]) {
          if ((sts[st][k] || []).some(v => v > 100)) hasOverPot = true;
        }
      }
    }
    const res = calcVram(c, sts);
    const el = document.getElementById("hvram_" + h.key);
    if (el) {
      const col = res.vramGb <= 72 ? "var(--green)" : (res.vramGb <= 132 ? "var(--amber)" : "var(--red)");
      el.innerHTML = `<span style="color:${col};font-weight:700;">~${res.vramGb.toFixed(0)} GB</span> <span style="color:var(--muted);">(${res.fCh}f/${res.totREdges}r)</span>`;
    }
    if (res.vramGb > worst.vramGb) worst = Object.assign({ name: h.name }, res);
  }
  document.getElementById("ploWarn").style.display = hasOverPot ? "block" : "none";

  const v = worst.vramGb;
  const vColor = v <= 72 ? "var(--green)" : (v <= 132 ? "var(--amber)" : "var(--red)");
  const fitLabel = v <= 44 ? "Fits 48GB L40S" : (v <= 74 ? "Fits 80GB A100" : (v <= 90 ? "Fits 96GB PRO 6000" : (v <= 132 ? "Fits 144GB H200 ($2.21/hr)" : "TOO BIG (>140GB)")));
  document.getElementById("summaryBar").innerHTML = `
    <span>Max Texture: <b>${worst.name}</b></span>
    <span>Flop Chance: <b>${worst.fCh}</b></span>
    <span>River Edges: <b>${worst.totREdges}</b></span>
    <span>Peak VRAM: <b style="color:${vColor};font-size:14px;">~${v.toFixed(1)} GB</b> <span style="color:${vColor};">(${fitLabel})</span></span>
  `;
}

function applyConfig(cfg) {
  document.getElementById("game").value = cfg.game;
  document.getElementById("run_label").value = cfg.run_label;
  document.getElementById("pot_bb").value = cfg.pot_bb;
  document.getElementById("stack_bb").value = cfg.stack_bb;
  document.getElementById("rake_pct").value = cfg.rake_pct;
  document.getElementById("rake_cap_bb").value = cfg.rake_cap_bb;
  document.getElementById("num_flops").value = cfg.num_flops;
  document.getElementById("max_rivers").value = cfg.max_rivers;
  document.getElementById("iters").value = cfg.iters;
  document.getElementById("allin_threshold").value = cfg.allin_threshold;
  document.getElementById("add_allin").checked = !!cfg.add_allin;
  document.getElementById("oop_range").value = cfg.oop_range || "";
  document.getElementById("ip_range").value = cfg.ip_range || "";
  document.getElementById("cloud_mode").value = (cfg.cloud && cfg.cloud.mode) || "spot";
  document.getElementById("gpu_preference").value = (cfg.cloud && cfg.cloud.gpu_preference) || "4x_h200_140gb_spot";
  document.getElementById("s3_prefix").value = (cfg.cloud && cfg.cloud.s3_prefix) || "";
  document.getElementById("use_heuristics").checked = (cfg.use_heuristics !== undefined) ? !!cfg.use_heuristics : true;
  stateHeuristics = deepCopy(cfg.heuristics);
  activeHeur = "monotone";
  renderHeuristicTabs();
  renderActiveStreets();
  toggleUseHeuristics();
}

function updatePresetHighlight() {
  for (const k of Object.keys(PRESETS)) {
    const el = document.getElementById("pbtn_" + k);
    if (el) el.classList.toggle("active", k === activePreset);
  }
}

function loadPreset(name) {
  activePreset = name;
  updatePresetHighlight();
  applyConfig(PRESETS[name]);
  document.getElementById("saveMsg").textContent = "";
}

async function saveCurrentPreset() {
  saveActiveStreetsToState();
  const cfg = collectMeta();
  PRESETS[activePreset] = deepCopy(cfg);
  const resp = await fetch("/save-preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset: activePreset, config: cfg }),
  });
  const msg = document.getElementById("saveMsg");
  msg.textContent = resp.ok ? `Saved "${activePreset}"!` : "Save failed";
  setTimeout(() => { if (msg.textContent.startsWith("Saved")) msg.textContent = ""; }, 2500);
}

async function resetCurrentPreset() {
  PRESETS[activePreset] = deepCopy(DEFAULT_PRESETS[activePreset]);
  applyConfig(PRESETS[activePreset]);
  await fetch("/save-preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset: activePreset, config: PRESETS[activePreset] }),
  });
  const msg = document.getElementById("saveMsg");
  msg.textContent = `Reset "${activePreset}"`;
  setTimeout(() => { msg.textContent = ""; }, 2000);
}

function onGameChange() {
  if (document.getElementById("game").value === "PLO4") document.getElementById("add_allin").checked = false;
  saveActiveStreetsToState();
  renderActiveStreets();
  updateAllVram();
}

async function submitForm(ev) {
  ev.preventDefault();
  saveActiveStreetsToState();
  const cfg = collectMeta();
  // Also auto-cache into the active preset on submit
  PRESETS[activePreset] = deepCopy(cfg);
  await fetch("/save-preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset: activePreset, config: cfg }),
  });
  const resp = await fetch("/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  if (resp.ok) {
    document.getElementById("app").innerHTML = `
      <div class="done-box">
        <h1>Per-Texture Tree Config Submitted!</h1>
        <p style="color:var(--muted);">Saved to <code>__OUT_PATH__</code> (and cached to preset <code>${activePreset}</code>). You can close this tab.</p>
        <pre>${JSON.stringify(cfg, null, 2)}</pre>
      </div>
    `;
  }
}

loadPreset(INITIAL_PRESET);
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--preset", default="plo4_100bb_srp", choices=list(PRESETS.keys()))
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    cache_path = os.path.expanduser("~/.cache/solver-studio/tree_presets.json")
    merged_presets = json.loads(json.dumps(PRESETS))
    if os.path.exists(cache_path):
        try:
            saved = json.load(open(cache_path, "r", encoding="utf-8"))
            legacy_map = {
                "straight_tt": "connected_wet", "straight_rb": "connected_wet",
                "broadway": "high_dry", "ace_high_dry": "high_dry",
                "mid_low_tt": "mid_low", "mid_low_rb": "mid_low",
            }
            for k, v in saved.items():
                if k in merged_presets and isinstance(v, dict) and "heuristics" in v:
                    base_h = merged_presets[k]["heuristics"]
                    sav_h = v["heuristics"]
                    new_h = {}
                    for hk in base_h:
                        if hk in sav_h:
                            new_h[hk] = sav_h[hk]
                        elif hk in legacy_map and legacy_map[hk] in sav_h:
                            new_h[hk] = json.loads(json.dumps(sav_h[legacy_map[hk]]))
                        else:
                            new_h[hk] = base_h[hk]
                    v["heuristics"] = new_h
                    merged_presets[k] = v
        except Exception:
            pass

    html = (
        HTML_TEMPLATE
        .replace("__DEFAULT_PRESETS_JSON__", json.dumps(PRESETS))
        .replace("__PRESETS_JSON__", json.dumps(merged_presets))
        .replace("__INITIAL_PRESET__", args.preset)
        .replace("__OUT_PATH__", args.out)
    )
    done_ev = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            if self.path == "/save-preset":
                payload = json.loads(body)
                pname, pcfg = payload["preset"], payload["config"]
                merged_presets[pname] = pcfg
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(merged_presets, f, indent=2)
                    f.write("\n")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                return
            if self.path != "/submit":
                self.send_response(404)
                self.end_headers()
                return
            data = json.loads(body)
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.write("\n")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            done_ev.set()

    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[TreeConfigForm] Listening at {url} -> will write {args.out}", flush=True)

    if not args.no_open:
        env = os.environ.copy()
        env.setdefault("DISPLAY", ":1")
        subprocess.Popen(["xdg-open", url], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        done_ev.wait()
    finally:
        httpd.shutdown()
        httpd.server_close()
    print(f"[TreeConfigForm] Submitted and saved to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
