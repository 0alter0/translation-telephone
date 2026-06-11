#!/usr/bin/env python3
"""
translate_gui.py — NLLB Telephone Translator GUI
"""

from __future__ import annotations

import json
import queue
import random
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME    = "facebook/nllb-200-distilled-1.3B"
EN_LANG       = "eng_Latn"
SETTINGS_FILE = Path(__file__).parent / "translate_settings.json"
# might add custom colors but its that important to me
BG      = "#1e1e2e"
BG2     = "#181825"
BG3     = "#313244"
BG4     = "#45475a"
ACCENT  = "#cba6f7"
GREEN   = "#a6e3a1"
RED     = "#f38ba8"
YELLOW  = "#f9e2af"
BLUE    = "#89b4fa"
PEACH   = "#fab387"
TEXT    = "#cdd6f4"
SUBTEXT = "#a6adc8"


class Worker:
    def __init__(self, q: queue.Queue):
        self.q      = q
        self.model  = None
        self.tok    = None
        self.device = None
        self.langs  = []

    def post(self, kind: str, **kw):
        self.q.put({"kind": kind, **kw})

    def load(self):
        try:
            self.post("status", text="Checking GPU…", color=YELLOW)
            if not torch.cuda.is_available():
                self.post("status", text="ERROR: No CUDA GPU found", color=RED)
                return
            self.device = torch.device("cuda")
            gpu  = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3

            self.post("status", text=f"Loading tokenizer…  [{gpu}]", color=YELLOW)
            self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.post("tokenizer_ready")

            self.post("status", text=f"Loading model…  [{gpu}]", color=YELLOW)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            ).to(self.device)
            self.model.eval()
            self.model = torch.compile(self.model, mode="reduce-overhead")
            torch.backends.cudnn.benchmark        = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32       = True

            self.langs = [
                t for t in self.tok.additional_special_tokens
                if isinstance(t, str) and "_" in t and t != EN_LANG
            ]

            self.post("status",
                      text=f"Ready  ·  {gpu}  ·  {vram:.1f} GB VRAM  ·  {len(self.langs)+1} languages",
                      color=GREEN)
            self.post("model_ready")

        except Exception as e:
            self.post("status", text=f"Load error: {e}", color=RED)

    def count_tokens(self, text: str) -> int:
        if self.tok is None:
            return -1
        self.tok.src_lang = EN_LANG
        ids = self.tok(text, return_tensors="pt", truncation=False).input_ids
        return int(ids.shape[1])

    def _hop(self, text, src, tgt, cfg: dict):
        self.tok.src_lang = src
        inputs = self.tok(text, return_tensors="pt",
                          truncation=True, max_length=cfg["max_in"])
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kw = dict(
            forced_bos_token_id          = self.tok.convert_tokens_to_ids(tgt),
            max_new_tokens               = cfg["max_out"],
            min_new_tokens               = cfg["min_out"],
            num_beams                    = cfg["beams"],
            early_stopping               = cfg["early_stop"],
            repetition_penalty           = cfg["rep_pen"],
            no_repeat_ngram_size         = cfg["no_rep_n"],
            encoder_no_repeat_ngram_size = cfg["enc_no_rep_n"],
        )
        if cfg["do_sample"]:
            gen_kw["do_sample"]   = True
            gen_kw["temperature"] = cfg["temperature"]
            if cfg["top_k"] > 0:
                gen_kw["top_k"]   = cfg["top_k"]
            if cfg["top_p"] < 1.0:
                gen_kw["top_p"]   = cfg["top_p"]

        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kw)
        return self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    def run(self, text: str, cfg: dict):
        try:
            if cfg["seed"] > 0:
                random.seed(cfg["seed"])
                torch.manual_seed(cfg["seed"])

            chain      = random.choices(self.langs, k=cfg["hops"])
            hops       = chain + [EN_LANG]
            total_hops = len(hops)

            self.post("run_start", total=total_hops)

            src     = EN_LANG
            cur     = text
            t_total = time.time()

            for idx, tgt in enumerate(hops):
                self.post("hop_progress", hop=idx+1, total=total_hops, src=src, tgt=tgt)
                t0  = time.time()
                cur = self._hop(cur, src, tgt, cfg)
                dt  = time.time() - t0
                self.post("hop_done",
                          hop=idx, src=src, tgt=tgt, text=cur,
                          elapsed=dt, chars=len(cur), words=len(cur.split()))
                src = tgt

            self.post("run_done", result=cur, total=time.time() - t_total)

        except Exception as e:
            self.post("run_error", msg=str(e))

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NLLB Telephone Translator")
        self.configure(bg=BG)
        self.minsize(1050, 750)

        self._q         = queue.Queue()
        self._worker    = Worker(self._q)
        self._busy      = False
        self._hops      = []
        self._token_job = None
        self._tok_ready = False

        self._style()
        self._build()
        self._load_settings()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll()

        threading.Thread(target=self._worker.load, daemon=True).start()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".",
            background=BG, foreground=TEXT,
            fieldbackground=BG2, troughcolor=BG3,
            bordercolor=BG3, darkcolor=BG3, lightcolor=BG3,
            selectbackground=ACCENT, selectforeground=BG,
            insertcolor=TEXT)
        s.configure("TLabel",    background=BG, foreground=TEXT)
        s.configure("TFrame",    background=BG)
        s.configure("TLabelframe", background=BG, foreground=ACCENT,
                    bordercolor=BG4, relief="solid")
        s.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                    font=("Segoe UI", 9, "bold"))
        s.configure("TCheckbutton", background=BG, foreground=TEXT, focuscolor=BG)
        s.map("TCheckbutton",
              background=[("active", BG)], foreground=[("active", ACCENT)])
        s.configure("TRadiobutton", background=BG, foreground=TEXT, focuscolor=BG)
        s.map("TRadiobutton",
              background=[("active", BG)], foreground=[("active", ACCENT)])
        s.configure("TButton",
            background=ACCENT, foreground=BG,
            font=("Segoe UI", 10, "bold"), padding=(16, 7))
        s.map("TButton",
            background=[("active", "#b4befe"), ("disabled", BG3)],
            foreground=[("disabled", SUBTEXT)])
        s.configure("Small.TButton",
            background=BG3, foreground=TEXT,
            font=("Segoe UI", 9), padding=(8, 4))
        s.map("Small.TButton",
            background=[("active", BG4), ("disabled", BG2)],
            foreground=[("disabled", SUBTEXT)])
        s.configure("TSpinbox",
            fieldbackground=BG2, foreground=TEXT,
            arrowcolor=SUBTEXT, insertcolor=TEXT)
        s.configure("Treeview",
            background=BG2, foreground=TEXT,
            fieldbackground=BG2, rowheight=22)
        s.configure("Treeview.Heading",
            background=BG3, foreground=ACCENT,
            font=("Segoe UI", 9, "bold"))
        s.map("Treeview",
            background=[("selected", BG3)], foreground=[("selected", TEXT)])
        s.configure("TScrollbar",
            background=BG3, troughcolor=BG2, arrowcolor=SUBTEXT)

    def _build(self):
        self._status_var = tk.StringVar(value="Loading model…")
        self._status_lbl = ttk.Label(self, textvariable=self._status_var,
                                     font=("Segoe UI", 9), foreground=YELLOW)
        self._status_lbl.pack(fill=tk.X, padx=14, pady=(8, 0))
        ttk.Separator(self).pack(fill=tk.X, padx=10, pady=3)

        io = ttk.Frame(self)
        io.pack(fill=tk.BOTH, expand=True, padx=12)
        io.columnconfigure(0, weight=1)
        io.columnconfigure(1, weight=1)
        io.rowconfigure(1, weight=1)

        in_hdr = ttk.Frame(io)
        in_hdr.grid(row=0, column=0, sticky="ew", padx=6, pady=(4, 2))
        ttk.Label(in_hdr, text="Input",
                  font=("Segoe UI", 10, "bold"), foreground=ACCENT).pack(side=tk.LEFT)
        self._match_target = tk.StringVar(value="max")
        ttk.Radiobutton(in_hdr, text="→ Max", variable=self._match_target,
                        value="max").pack(side=tk.RIGHT, padx=(0, 2))
        ttk.Radiobutton(in_hdr, text="→ Min", variable=self._match_target,
                        value="min").pack(side=tk.RIGHT, padx=(0, 4))
        self._match_btn = ttk.Button(in_hdr, text="Match tokens",
                                     style="Small.TButton",
                                     command=self._match_tokens,
                                     state=tk.DISABLED)
        self._match_btn.pack(side=tk.RIGHT, padx=(0, 6))
        self._tok_count_var = tk.StringVar(value="— tokens")
        ttk.Label(in_hdr, textvariable=self._tok_count_var,
                  foreground=SUBTEXT, font=("Segoe UI", 9)).pack(side=tk.RIGHT, padx=(8, 8))

        out_hdr = ttk.Frame(io)
        out_hdr.grid(row=0, column=1, sticky="ew", padx=6, pady=(4, 2))
        ttk.Label(out_hdr, text="Output",
                  font=("Segoe UI", 10, "bold"), foreground=ACCENT).pack(side=tk.LEFT)
        self._copy_btn = ttk.Button(out_hdr, text="Copy",
                                    style="Small.TButton",
                                    command=self._copy_output,
                                    state=tk.DISABLED)
        self._copy_btn.pack(side=tk.RIGHT)

        in_f = ttk.Frame(io)
        in_f.grid(row=1, column=0, sticky="nsew", padx=(6, 4), pady=4)
        self._input_box = tk.Text(in_f, height=7, wrap=tk.WORD,
                                  bg=BG2, fg=TEXT, insertbackground=TEXT,
                                  relief=tk.FLAT, font=("Segoe UI", 10),
                                  padx=8, pady=6,
                                  selectbackground=ACCENT, selectforeground=BG)
        in_sb = ttk.Scrollbar(in_f, orient=tk.VERTICAL, command=self._input_box.yview)
        self._input_box.configure(yscrollcommand=in_sb.set)
        self._input_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        in_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._input_box.bind("<KeyRelease>", self._schedule_token_count)

        out_f = ttk.Frame(io)
        out_f.grid(row=1, column=1, sticky="nsew", padx=(4, 6), pady=4)
        self._output_box = tk.Text(out_f, height=7, wrap=tk.WORD,
                                   bg=BG2, fg=GREEN, insertbackground=TEXT,
                                   relief=tk.FLAT, font=("Segoe UI", 10),
                                   padx=8, pady=6, state=tk.DISABLED,
                                   selectbackground=ACCENT, selectforeground=BG)
        out_sb = ttk.Scrollbar(out_f, orient=tk.VERTICAL, command=self._output_box.yview)
        self._output_box.configure(yscrollcommand=out_sb.set)
        self._output_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        out_sb.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Separator(self).pack(fill=tk.X, padx=10, pady=3)

        # settings
        sf = ttk.Frame(self)
        sf.pack(fill=tk.X, padx=12, pady=2)
        self._sv = {}

        g = ttk.LabelFrame(sf, text=" Chain ")
        g.pack(side=tk.LEFT, padx=(0, 8), pady=2, fill=tk.Y)
        for r, (lbl, key, lo, hi, dflt) in enumerate([
            ("Hops",         "hops",  1, 2000, 5),
            ("Beams",        "beams", 1, 10,   3),
            ("Seed (0=rnd)", "seed",  0, 9999, 0),
        ]):
            ttk.Label(g, text=lbl, foreground=SUBTEXT,
                      font=("Segoe UI", 9)).grid(row=r, column=0, sticky="e", padx=(8,4), pady=3)
            var = tk.IntVar(value=dflt)
            ttk.Spinbox(g, from_=lo, to=hi, textvariable=var,
                        width=7, font=("Segoe UI", 10)).grid(
                row=r, column=1, sticky="w", padx=(0, 8), pady=3)
            self._sv[key] = var

        g = ttk.LabelFrame(sf, text=" Tokens ")
        g.pack(side=tk.LEFT, padx=(0, 8), pady=2, fill=tk.Y)
        for r, (lbl, key, lo, hi, dflt) in enumerate([
            ("Max input",  "max_in",  16, 1024, 512),
            ("Max output", "max_out", 16, 1024, 128),
            ("Min output", "min_out",  0,  512,   0),
        ]):
            ttk.Label(g, text=lbl, foreground=SUBTEXT,
                      font=("Segoe UI", 9)).grid(row=r, column=0, sticky="e", padx=(8,4), pady=3)
            var = tk.IntVar(value=dflt)
            ttk.Spinbox(g, from_=lo, to=hi, textvariable=var,
                        width=7, font=("Segoe UI", 10)).grid(
                row=r, column=1, sticky="w", padx=(0, 8), pady=3)
            self._sv[key] = var
        self._early_stop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="Early stopping",
                        variable=self._early_stop_var).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=8, pady=3)

        g = ttk.LabelFrame(sf, text=" Sampling ")
        g.pack(side=tk.LEFT, padx=(0, 8), pady=2, fill=tk.Y)
        self._do_sample_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="do_sample",
                        variable=self._do_sample_var,
                        command=self._toggle_sampling).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=8, pady=3)
        self._samp_widgets = []
        for r, (lbl, key, lo, hi, dflt, inc, fmt) in enumerate([
            ("Temperature", "temperature", 0.01, 5.0, 1.0, 0.05, "%.2f"),
            ("Top-k",       "top_k",       0,    200, 0,   1,    None),
            ("Top-p",       "top_p",       0.0,  1.0, 1.0, 0.05, "%.2f"),
        ]):
            lw = ttk.Label(g, text=lbl, foreground=SUBTEXT, font=("Segoe UI", 9))
            lw.grid(row=r+1, column=0, sticky="e", padx=(8,4), pady=3)
            var = tk.DoubleVar(value=dflt) if fmt else tk.IntVar(value=dflt)
            kw  = dict(from_=lo, to=hi, textvariable=var, width=7,
                       font=("Segoe UI", 10), increment=inc, state=tk.DISABLED)
            if fmt:
                kw["format"] = fmt
            sp = ttk.Spinbox(g, **kw)
            sp.grid(row=r+1, column=1, sticky="w", padx=(0, 8), pady=3)
            self._sv[key] = var
            self._samp_widgets.append((lw, sp))

        g = ttk.LabelFrame(sf, text=" Repetition ")
        g.pack(side=tk.LEFT, padx=(0, 8), pady=2, fill=tk.Y)
        for r, (lbl, key, lo, hi, dflt, inc, fmt) in enumerate([
            ("Rep. penalty",         "rep_pen",      1.0, 3.0, 1.2, 0.05, "%.2f"),
            ("No-repeat n-gram",     "no_rep_n",     0,   10,  3,   1,    None),
            ("Enc no-repeat n-gram", "enc_no_rep_n", 0,   10,  0,   1,    None),
        ]):
            ttk.Label(g, text=lbl, foreground=SUBTEXT,
                      font=("Segoe UI", 9)).grid(row=r, column=0, sticky="e", padx=(8,4), pady=3)
            var = tk.DoubleVar(value=dflt) if fmt else tk.IntVar(value=dflt)
            kw  = dict(from_=lo, to=hi, textvariable=var, width=7,
                       font=("Segoe UI", 10), increment=inc)
            if fmt:
                kw["format"] = fmt
            ttk.Spinbox(g, **kw).grid(row=r, column=1, sticky="w", padx=(0, 8), pady=3)
            self._sv[key] = var

        bf = ttk.Frame(sf)
        bf.pack(side=tk.LEFT, padx=(8, 0), pady=2, fill=tk.Y)
        self._go_btn = ttk.Button(bf, text="▶  Translate",
                                  command=self._go, state=tk.DISABLED)
        self._go_btn.pack(pady=(12, 4))
        self._progress_var = tk.StringVar(value="")
        ttk.Label(bf, textvariable=self._progress_var,
                  foreground=YELLOW, font=("Segoe UI", 8),
                  wraplength=110).pack(pady=(0, 4))

        ttk.Separator(self).pack(fill=tk.X, padx=10, pady=3)

        # hop table
        ttk.Label(self, text="Hop log",
                  font=("Segoe UI", 10, "bold"),
                  foreground=ACCENT).pack(anchor="w", padx=14, pady=(2, 0))

        tf = ttk.Frame(self)
        tf.pack(fill=tk.BOTH, expand=False, padx=12, pady=(2, 0))
        cols   = ("hop","from","to","time","chars","words","delta_c","delta_w","preview")
        hdrs   = ("#","From","To","Time(s)","Chars","Words","ΔChars","ΔWords","Text preview")
        widths = (32, 110, 110, 64, 60, 60, 64, 64, 0)
        self._tree = ttk.Treeview(tf, columns=cols, show="headings", height=6)
        for col, hdr, w in zip(cols, hdrs, widths):
            self._tree.heading(col, text=hdr)
            kw = dict(width=w) if w else dict(minwidth=200, stretch=True)
            self._tree.column(col, anchor="center" if w < 100 else "w", **kw)
        self._tree.tag_configure("en",   background="#1e2a1e", foreground=GREEN)
        self._tree.tag_configure("slow", background="#2a1e1e", foreground=PEACH)
        vsb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        self._tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Separator(self).pack(fill=tk.X, padx=10, pady=3)

        ttk.Label(self, text="Summary",
                  font=("Segoe UI", 10, "bold"),
                  foreground=ACCENT).pack(anchor="w", padx=14)
        self._stats_var = tk.StringVar(value="—")
        ttk.Label(self, textvariable=self._stats_var,
                  foreground=SUBTEXT, font=("Segoe UI", 9),
                  justify=tk.LEFT, wraplength=1020).pack(
            anchor="w", padx=14, pady=(2, 10))

    def _schedule_token_count(self, _event=None):
        if self._token_job is not None:
            self.after_cancel(self._token_job)
        self._token_job = self.after(400, self._do_token_count)

    def _do_token_count(self):
        self._token_job = None
        if not self._tok_ready:
            return
        text = self._input_box.get("1.0", tk.END).strip()
        if not text:
            self._tok_count_var.set("— tokens")
            return
        def _count():
            n = self._worker.count_tokens(text)
            self.after(0, lambda: self._tok_count_var.set(
                f"{n} tokens" if n >= 0 else "— tokens"))
        threading.Thread(target=_count, daemon=True).start()

    def _match_tokens(self):
        text = self._input_box.get("1.0", tk.END).strip()
        if not text or not self._tok_ready:
            return
        def _apply():
            n = self._worker.count_tokens(text)
            if n < 0:
                return
            target = self._match_target.get()
            key    = "min_out" if target == "min" else "max_out"
            lo     = 0 if target == "min" else 16
            hi     = 512 if target == "min" else 1024
            self.after(0, lambda: self._sv[key].set(max(lo, min(hi, n))))
            self.after(0, lambda: self._tok_count_var.set(
                f"{n} tokens → {target} output set"))
        threading.Thread(target=_apply, daemon=True).start()

    def _load_settings(self):
        if not SETTINGS_FILE.exists():
            return
        try:
            with SETTINGS_FILE.open() as f:
                s = json.load(f)
            for key, var in self._sv.items():
                if key in s:
                    var.set(s[key])
            if "do_sample"    in s: self._do_sample_var.set(s["do_sample"])
            if "early_stop"   in s: self._early_stop_var.set(s["early_stop"])
            if "match_target" in s: self._match_target.set(s["match_target"])
            self._toggle_sampling()
        except Exception:
            pass

    def _save_settings(self):
        try:
            s = {k: v.get() for k, v in self._sv.items()}
            s["do_sample"]    = self._do_sample_var.get()
            s["early_stop"]   = self._early_stop_var.get()
            s["match_target"] = self._match_target.get()
            with SETTINGS_FILE.open("w") as f:
                json.dump(s, f, indent=2)
        except Exception:
            pass

    def _on_close(self):
        self._save_settings()
        self.destroy()

    def _toggle_sampling(self):
        state = tk.NORMAL if self._do_sample_var.get() else tk.DISABLED
        for _, sp in self._samp_widgets:
            sp.configure(state=state)

    def _go(self):
        text = self._input_box.get("1.0", tk.END).strip()
        if not text or self._busy:
            return
        self._save_settings()
        self._busy = True
        self._hops = []
        self._go_btn.configure(state=tk.DISABLED)
        self._copy_btn.configure(state=tk.DISABLED)
        self._set_output("")
        self._stats_var.set("—")
        self._progress_var.set("")
        for r in self._tree.get_children():
            self._tree.delete(r)

        cfg = {
            "hops":         self._sv["hops"].get(),
            "beams":        self._sv["beams"].get(),
            "seed":         self._sv["seed"].get(),
            "max_in":       self._sv["max_in"].get(),
            "max_out":      self._sv["max_out"].get(),
            "min_out":      self._sv["min_out"].get(),
            "early_stop":   self._early_stop_var.get(),
            "do_sample":    self._do_sample_var.get(),
            "temperature":  self._sv["temperature"].get(),
            "top_k":        int(self._sv["top_k"].get()),
            "top_p":        self._sv["top_p"].get(),
            "rep_pen":      self._sv["rep_pen"].get(),
            "no_rep_n":     self._sv["no_rep_n"].get(),
            "enc_no_rep_n": self._sv["enc_no_rep_n"].get(),
        }
        threading.Thread(target=self._worker.run,
                         args=(text, cfg), daemon=True).start()

    def _poll(self):
        try:
            while True:
                self._handle(self._q.get_nowait())
        except queue.Empty:
            pass
        self.after(50, self._poll)

    def _handle(self, msg: dict):
        k = msg["kind"]
        if k == "status":
            self._status_var.set(msg["text"])
            self._status_lbl.configure(foreground=msg["color"])
        elif k == "tokenizer_ready":
            self._tok_ready = True
            self._match_btn.configure(state=tk.NORMAL)
            self._schedule_token_count()
        elif k == "model_ready":
            self._go_btn.configure(state=tk.NORMAL)
        elif k == "hop_progress":
            self._progress_var.set(
                f"Hop {msg['hop']}/{msg['total']}\n{msg['src']} → {msg['tgt']}")
        elif k == "hop_done":
            prev = self._hops[-1] if self._hops else None
            dc   = msg["chars"] - (prev["chars"] if prev else
                   len(self._input_box.get("1.0", tk.END).strip()))
            dw   = msg["words"] - (prev["words"] if prev else
                   len(self._input_box.get("1.0", tk.END).strip().split()))
            self._hops.append({
                "hop": msg["hop"], "src": msg["src"], "tgt": msg["tgt"],
                "elapsed": msg["elapsed"],
                "chars": msg["chars"], "words": msg["words"],
            })
            tag = "en" if msg["tgt"] == EN_LANG else ""
            self._tree.insert("", tk.END, tag=tag, values=(
                msg["hop"]+1, msg["src"], msg["tgt"],
                f"{msg['elapsed']:.2f}",
                msg["chars"], msg["words"],
                f"{dc:+d}", f"{dw:+d}",
                msg["text"][:120].replace("\n", " "),
            ))
            kids = self._tree.get_children()
            if kids:
                self._tree.see(kids[-1])
        elif k == "run_done":
            self._set_output(msg["result"])
            self._progress_var.set("")
            self._busy = False
            self._go_btn.configure(state=tk.NORMAL)
            self._copy_btn.configure(state=tk.NORMAL)
            self._build_summary(msg["total"])
        elif k == "run_error":
            self._set_output(f"ERROR: {msg['msg']}")
            self._progress_var.set("")
            self._busy = False
            self._go_btn.configure(state=tk.NORMAL)

    def _build_summary(self, total: float):
        if not self._hops:
            return
        times   = [h["elapsed"] for h in self._hops]
        avg     = sum(times) / len(times)
        slowest = max(self._hops, key=lambda h: h["elapsed"])
        fastest = min(self._hops, key=lambda h: h["elapsed"])
        in_text    = self._input_box.get("1.0", tk.END).strip()
        in_c, in_w = len(in_text), len(in_text.split())
        out_c   = self._hops[-1]["chars"]
        out_w   = self._hops[-1]["words"]
        dc_pct  = (out_c - in_c) / max(in_c, 1) * 100
        dw_pct  = (out_w - in_w) / max(in_w, 1) * 100
        lang_freq: dict[str, int] = {}
        for h in self._hops:
            lang_freq[h["tgt"]] = lang_freq.get(h["tgt"], 0) + 1
        lang_str = "  ".join(
            f"{l}({n})" for l, n in sorted(lang_freq.items(), key=lambda x: -x[1]))
        for i, child in enumerate(self._tree.get_children()):
            if self._hops[i]["elapsed"] == slowest["elapsed"]:
                tags = list(self._tree.item(child, "tags"))
                if "slow" not in tags:
                    tags.append("slow")
                self._tree.item(child, tags=tags)
        self._stats_var.set(
            f"Total: {total:.2f}s   Avg/hop: {avg:.2f}s   "
            f"Fastest: hop {fastest['hop']+1} ({fastest['elapsed']:.2f}s)   "
            f"Slowest: hop {slowest['hop']+1} ({slowest['elapsed']:.2f}s)\n"
            f"Chars: {in_c} → {out_c} ({dc_pct:+.1f}%)   "
            f"Words: {in_w} → {out_w} ({dw_pct:+.1f}%)\n"
            f"Languages visited: {lang_str}"
        )

    def _set_output(self, text: str):
        self._output_box.configure(state=tk.NORMAL)
        self._output_box.delete("1.0", tk.END)
        self._output_box.insert("1.0", text)
        self._output_box.configure(state=tk.DISABLED)

    def _copy_output(self):
        self.clipboard_clear()
        self.clipboard_append(self._output_box.get("1.0", tk.END).strip())


if __name__ == "__main__":
    app = App()
    app.mainloop()
