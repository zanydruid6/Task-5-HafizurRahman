"""
app.py -- Main application window for the Plan Complexity Score tool.

Layout: fixed left sidebar (navigation + brand) + swappable content panes:
    1. Analyze Plan   - load a DICOM RTPLAN (or demo plan), see score + prediction
    2. Batch Triage   - analyze a folder of plans, rank by predicted risk
    3. Train Model    - import your own plan/QA CSV to retrain the regressor
    4. About / Method - transparent methodology + limitations statement
"""
import os
import sys
import glob
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.dicom_parser import RTPlanParser, PYDICOM_AVAILABLE
from core import complexity_metrics as cm
from core import data_simulator as ds
from core.rule_based_scorer import score_plan, DEFAULT_WEIGHTS
from core.ml_predictor import GammaPassPredictor, FEATURE_COLUMNS
from . import theme
from .widgets import GaugeWidget, ContributionBarWidget, ApertureViewWidget

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


class SidebarButton(ctk.CTkButton):
    def __init__(self, master, text, command, **kwargs):
        super().__init__(
            master, text=text, command=command, anchor="w",
            fg_color=theme.BG_PANEL_RAISED, hover_color=theme.BG_INPUT,
            text_color=theme.TEXT_SECONDARY, font=theme.FONT_BODY_BOLD,
            corner_radius=8, height=42, **kwargs,
        )

    def set_active(self, active: bool):
        if active:
            self.configure(fg_color=theme.BG_INPUT, text_color=theme.CYAN_DIM)
        else:
            self.configure(fg_color="transparent", text_color=theme.TEXT_SECONDARY)


class Card(ctk.CTkFrame):
    def __init__(self, master, title=None, **kwargs):
        super().__init__(master, fg_color=theme.BG_PANEL, corner_radius=12,
                         border_width=1, border_color=theme.BORDER, **kwargs)
        if title:
            lbl = ctk.CTkLabel(self, text=title, font=theme.FONT_H3, text_color=theme.TEXT_PRIMARY)
            lbl.pack(anchor="w", padx=18, pady=(14, 4))


class PlanComplexityApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Plan Complexity Score  ·  QA Risk Decision Support")
        self.geometry("1360x860")
        self.minsize(1180, 760)
        self.configure(fg_color=theme.BG_VOID)

        self.predictor = GammaPassPredictor()
        self._bootstrap_model_async()

        self.current_plan = None
        self.current_features = None
        self.batch_results = []

        self._build_sidebar()
        self._build_content_area()
        self.panes = {}
        self._build_analyze_pane()
        self._build_batch_pane()
        self._build_train_pane()
        self._build_about_pane()
        self.show_pane("analyze")

    # ---------------------------------------------------------- bootstrap
    def _bootstrap_model_async(self):
        def work():
            if not self.predictor.load():
                df = ds.generate_training_dataset(n_samples=300, seed=42)
                self.predictor.train(df, source_label="synthetic")
        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------- sidebar
    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=232, fg_color=theme.BG_PANEL_RAISED, corner_radius=0)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=20, pady=(26, 30))
        ctk.CTkLabel(brand, text="◆", font=(theme.FONT_FAMILY, 22), text_color=theme.CYAN_DIM).pack(side="left")
        title_box = ctk.CTkFrame(brand, fg_color="transparent")
        title_box.pack(side="left", padx=(10, 0))
        ctk.CTkLabel(title_box, text="PLAN COMPLEXITY", font=(theme.FONT_FAMILY, 14, "bold"),
                    text_color=theme.TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(title_box, text="QA Risk Decision Support", font=(theme.FONT_FAMILY, 10),
                    text_color=theme.TEXT_MUTED).pack(anchor="w")

        nav = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav.pack(fill="x", padx=14)
        self.nav_buttons = {}
        for key, label, icon in [
            ("analyze", "Analyze Plan", "▣"),
            ("batch", "Batch QA Triage", "☰"),
            ("train", "Train on My Data", "▲"),
            ("about", "Methodology", "ℹ"),
        ]:
            btn = SidebarButton(nav, f"  {icon}   {label}", command=lambda k=key: self.show_pane(k))
            btn.pack(fill="x", pady=3)
            self.nav_buttons[key] = btn

        # model status footer
        footer = ctk.CTkFrame(sidebar, fg_color=theme.BG_INPUT, corner_radius=10)
        footer.pack(side="bottom", fill="x", padx=14, pady=18)
        ctk.CTkLabel(footer, text="MODEL STATUS", font=(theme.FONT_FAMILY, 10, "bold"),
                    text_color=theme.TEXT_MUTED).pack(anchor="w", padx=12, pady=(10, 0))
        self.model_status_label = ctk.CTkLabel(footer, text="Bootstrapping...", font=theme.FONT_SMALL,
                                               text_color=theme.CYAN_DIM, justify="left", wraplength=180)
        self.model_status_label.pack(anchor="w", padx=12, pady=(2, 10))
        self.after(600, self._poll_model_status)

    def _poll_model_status(self):
        if self.predictor.model is not None and self.predictor.metrics is not None:
            m = self.predictor.metrics
            src = "synthetic demo data" if m.trained_on == "synthetic" else "your institutional data"
            self.model_status_label.configure(
                text=f"Trained on {src}\nCV R² = {m.cv_r2_mean:.2f} ± {m.cv_r2_std:.2f}\nMAE = {m.mae:.1f} pts"
            )
        else:
            self.after(400, self._poll_model_status)

    # ---------------------------------------------------------- content switching
    def _build_content_area(self):
        self.content = ctk.CTkFrame(self, fg_color=theme.BG_VOID, corner_radius=0)
        self.content.pack(side="left", fill="both", expand=True)

    def show_pane(self, key):
        for k, btn in self.nav_buttons.items():
            btn.set_active(k == key)
        for k, pane in self.panes.items():
            pane.pack_forget()
        self.panes[key].pack(fill="both", expand=True, padx=28, pady=24)

    # ================================================================
    #  PANE 1: ANALYZE
    # ================================================================
    def _build_analyze_pane(self):
        pane = ctk.CTkFrame(self.content, fg_color="transparent")
        self.panes["analyze"] = pane

        header = ctk.CTkFrame(pane, fg_color="transparent")
        header.pack(fill="x", pady=(0, 18))
        ctk.CTkLabel(header, text="Analyze Plan", font=theme.FONT_H1,
                    text_color=theme.TEXT_PRIMARY).pack(side="left")

        btn_row = ctk.CTkFrame(header, fg_color="transparent")
        btn_row.pack(side="right")
        ctk.CTkButton(btn_row, text="⬆  Load DICOM RTPLAN", command=self.load_dicom_plan,
                     fg_color=theme.CYAN, hover_color=theme.CYAN_DIM, text_color=theme.TEXT_ON_ACCENT,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=38).pack(side="left", padx=6)
        ctk.CTkButton(btn_row, text="⚡ Load Demo Plan", command=self.load_demo_plan,
                     fg_color="transparent", border_width=1, border_color=theme.BORDER,
                     hover_color=theme.BG_INPUT, text_color=theme.TEXT_SECONDARY,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=38).pack(side="left", padx=6)

        self.plan_name_label = ctk.CTkLabel(pane, text="No plan loaded.", font=theme.FONT_BODY,
                                            text_color=theme.TEXT_MUTED)
        self.plan_name_label.pack(anchor="w", pady=(0, 14))

        body = ctk.CTkFrame(pane, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1, uniform="a")
        body.grid_columnconfigure(1, weight=1, uniform="a")
        body.grid_columnconfigure(2, weight=1, uniform="a")
        body.grid_rowconfigure(1, weight=1)

        # -- Card: rule-based gauge
        gauge_card = Card(body, title="Composite Complexity Score  (rule-based, P1)")
        gauge_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))
        self.gauge = GaugeWidget(gauge_card)
        self.gauge.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # -- Card: predicted gamma pass rate
        pred_card = Card(body, title="Predicted QA Gamma Pass Rate  (regression, P2)")
        pred_card.grid(row=0, column=1, sticky="nsew", padx=10, pady=(0, 10))
        self.pred_value_label = ctk.CTkLabel(pred_card, text="--", font=theme.FONT_SCORE,
                                             text_color=theme.TEXT_PRIMARY)
        self.pred_value_label.pack(pady=(10, 0))
        self.pred_sub_label = ctk.CTkLabel(pred_card, text="Load a plan to predict", font=theme.FONT_SMALL,
                                           text_color=theme.TEXT_MUTED)
        self.pred_sub_label.pack(pady=(0, 6))
        self.pred_recommend_label = ctk.CTkLabel(pred_card, text="", font=theme.FONT_BODY,
                                                 text_color=theme.TEXT_SECONDARY, wraplength=260, justify="left")
        self.pred_recommend_label.pack(padx=16, pady=(4, 16))

        # -- Card: plan summary
        summary_card = Card(body, title="Plan Summary")
        summary_card.grid(row=0, column=2, sticky="nsew", padx=(10, 0), pady=(0, 10))
        self.summary_text = ctk.CTkTextbox(summary_card, fg_color=theme.BG_INPUT, font=theme.FONT_MONO,
                                           text_color=theme.TEXT_SECONDARY, corner_radius=8,
                                           border_width=0, wrap="word")
        self.summary_text.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.summary_text.insert("1.0", "—")
        self.summary_text.configure(state="disabled")

        # -- Card: contribution bars
        contrib_card = Card(body, title="What's Driving the Complexity Score")
        contrib_card.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=(0, 10), pady=(0, 0))
        self.contrib_widget = ContributionBarWidget(contrib_card)
        self.contrib_widget.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # -- Card: aperture viewer
        aperture_card = Card(body, title="MLC Aperture Preview")
        aperture_card.grid(row=1, column=2, sticky="nsew", padx=(10, 0))
        controls = ctk.CTkFrame(aperture_card, fg_color="transparent")
        controls.pack(fill="x", padx=14)
        self.beam_selector = ctk.CTkOptionMenu(controls, values=["--"], command=self._on_beam_change,
                                               fg_color=theme.BG_INPUT, button_color=theme.BG_INPUT,
                                               button_hover_color=theme.CYAN_DIM, text_color=theme.TEXT_PRIMARY,
                                               font=theme.FONT_SMALL, width=120)
        self.beam_selector.pack(side="left", pady=6)
        self.cp_slider = ctk.CTkSlider(controls, from_=0, to=1, number_of_steps=1, command=self._on_cp_change,
                                       progress_color=theme.CYAN, button_color=theme.CYAN)
        self.cp_slider.pack(side="left", fill="x", expand=True, padx=10)
        self.aperture_widget = ApertureViewWidget(aperture_card)
        self.aperture_widget.pack(fill="both", expand=True, padx=10, pady=10)

    def _on_beam_change(self, *_):
        self._refresh_aperture_view()

    def _on_cp_change(self, *_):
        self._refresh_aperture_view()

    def _refresh_aperture_view(self):
        if not self.current_plan:
            return
        try:
            beam_idx = int(self.beam_selector.get().split(" ")[1]) - 1
        except Exception:
            beam_idx = 0
        beam = self.current_plan.beams[beam_idx]
        cp_idx = int(self.cp_slider.get())
        cp_idx = max(0, min(cp_idx, len(beam.control_points) - 1))
        cp = beam.control_points[cp_idx]
        self.aperture_widget.draw_aperture(cp.leaf_positions, beam.leaf_boundaries,
                                           title=f"{beam.beam_name} · CP {cp_idx+1}/{len(beam.control_points)} · Gantry {cp.gantry_angle:.0f}°")

    def load_dicom_plan(self):
        if not PYDICOM_AVAILABLE:
            messagebox.showerror("pydicom missing", "pydicom is not installed.")
            return
        path = filedialog.askopenfilename(title="Select RTPLAN DICOM file",
                                          filetypes=[("DICOM files", "*.dcm"), ("All files", "*.*")])
        if not path:
            return
        try:
            plan = RTPlanParser(path).parse()
            self._display_plan(plan)
        except Exception as e:
            messagebox.showerror("Failed to parse DICOM", str(e))

    def load_demo_plan(self):
        import random
        level = random.choice(["simple", "complex", "random"])
        plan = ds.generate_synthetic_plan(seed=random.randint(0, 99999), complexity_level=level)
        self._display_plan(plan, demo=True)

    def _display_plan(self, plan, demo=False):
        self.current_plan = plan
        self.plan_name_label.configure(
            text=f"{'[DEMO] ' if demo else ''}{plan.plan_label}  ·  Patient {plan.patient_id}  ·  {len(plan.beams)} beam(s)  ·  {plan.total_mu:.0f} MU"
        )

        features = cm.compute_plan_complexity(plan)
        self.current_features = features

        rb = score_plan(features)
        self.gauge.set_value(rb.total_score, rb.risk_label, rb.risk_color)
        self.contrib_widget.set_data(rb.contributions)

        if self.predictor.model is not None:
            pred = self.predictor.predict(features)
            self.pred_value_label.configure(text=f"{pred['predicted_gamma_pass_rate']:.1f}%",
                                            text_color=self._pass_rate_color(pred['predicted_gamma_pass_rate']))
            self.pred_sub_label.configure(
                text=f"± {pred['uncertainty_pm']:.1f} pts  ·  model R² {pred['model_r2']}  ·  trained on {pred['model_trained_on']} data")
            drivers = ", ".join(d[0].replace("mean_", "").replace("_", " ") for d in pred["top_drivers"][:3])
            recommend = self._recommend_text(pred['predicted_gamma_pass_rate'], rb.risk_label)
            self.pred_recommend_label.configure(text=f"Top drivers: {drivers}.\n\n{recommend}")

        beam_names = [f"Beam {i+1}" for i in range(len(plan.beams))]
        self.beam_selector.configure(values=beam_names)
        self.beam_selector.set(beam_names[0])
        max_cp = max(len(b.control_points) for b in plan.beams) - 1
        self.cp_slider.configure(to=max(max_cp, 1), number_of_steps=max(max_cp, 1))
        self.cp_slider.set(0)
        self._refresh_aperture_view()

        self.summary_text.configure(state="normal")
        self.summary_text.delete("1.0", "end")
        lines = [
            f"Beams:              {features['n_beams']}",
            f"Total MU:            {features['total_mu']:.0f}",
            f"Mean MCS:            {features['mean_mcs']:.3f}",
            f"Mean LSV:            {features['mean_lsv']:.3f}",
            f"Mean AAV:            {features['mean_aav']:.3f}",
            f"Mean leaf travel:    {features['mean_leaf_travel_mm']:.2f} mm",
            f"Small aperture freq: {features['mean_small_aperture_score']*100:.1f}%",
            f"Edge (jaggedness):   {features['mean_edge_metric']:.2f}",
            f"MU / control point:  {features['mean_mu_per_cp']:.2f}",
            f"Gantry speed var.:   {features['mean_gantry_speed_variability']:.3f}",
        ]
        self.summary_text.insert("1.0", "\n".join(lines))
        self.summary_text.configure(state="disabled")

    @staticmethod
    def _pass_rate_color(rate):
        if rate >= 95:
            return theme.RISK_LOW
        if rate >= 90:
            return theme.RISK_MODERATE
        if rate >= 85:
            return theme.RISK_HIGH
        return theme.RISK_VERY_HIGH

    @staticmethod
    def _recommend_text(rate, risk_label):
        if risk_label in ("Low",) and rate >= 95:
            return "Suggested action: standard QA measurement workflow is likely sufficient."
        if risk_label in ("Moderate",) or rate >= 90:
            return "Suggested action: standard QA, but review MLC sequence before delivery if time allows."
        return "Suggested action: flag for physicist review — consider full 2D/3D measurement, tighter tolerance, or plan re-optimization before treatment."

    # ================================================================
    #  PANE 2: BATCH TRIAGE
    # ================================================================
    def _build_batch_pane(self):
        pane = ctk.CTkFrame(self.content, fg_color="transparent")
        self.panes["batch"] = pane

        header = ctk.CTkFrame(pane, fg_color="transparent")
        header.pack(fill="x", pady=(0, 18))
        ctk.CTkLabel(header, text="Batch QA Triage", font=theme.FONT_H1,
                    text_color=theme.TEXT_PRIMARY).pack(side="left")
        btn_row = ctk.CTkFrame(header, fg_color="transparent")
        btn_row.pack(side="right")
        ctk.CTkButton(btn_row, text="⬆  Load Folder of RTPLANs", command=self.load_batch_folder,
                     fg_color=theme.CYAN, hover_color=theme.CYAN_DIM, text_color=theme.TEXT_ON_ACCENT,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=38).pack(side="left", padx=6)
        ctk.CTkButton(btn_row, text="⚡ Generate Demo Batch (10)", command=self.load_demo_batch,
                     fg_color="transparent", border_width=1, border_color=theme.BORDER,
                     hover_color=theme.BG_INPUT, text_color=theme.TEXT_SECONDARY,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=38).pack(side="left", padx=6)

        ctk.CTkLabel(pane, text="Ranks plans by predicted QA risk so physics time goes to the plans that need it most.",
                    font=theme.FONT_SMALL, text_color=theme.TEXT_MUTED).pack(anchor="w", pady=(0, 10))

        list_card = Card(pane)
        list_card.pack(fill="both", expand=True)

        header_row = ctk.CTkFrame(list_card, fg_color=theme.BG_PANEL_RAISED, corner_radius=0)
        header_row.pack(fill="x", padx=14, pady=(14, 0))
        for text, w in [("Plan", 3), ("Score", 1), ("Risk", 1), ("Pred. Gamma Pass", 1), ("Recommendation", 3)]:
            ctk.CTkLabel(header_row, text=text, font=theme.FONT_SMALL, text_color=theme.TEXT_MUTED,
                        width=100 * w, anchor="w").pack(side="left", padx=6, pady=8)

        self.batch_scroll = ctk.CTkScrollableFrame(list_card, fg_color="transparent")
        self.batch_scroll.pack(fill="both", expand=True, padx=14, pady=10)

    def load_batch_folder(self):
        if not PYDICOM_AVAILABLE:
            messagebox.showerror("pydicom missing", "pydicom is not installed.")
            return
        folder = filedialog.askdirectory(title="Select folder containing RTPLAN DICOM files")
        if not folder:
            return
        files = glob.glob(os.path.join(folder, "*.dcm"))
        if not files:
            messagebox.showinfo("No files found", "No .dcm files found in that folder.")
            return
        plans = []
        for f in files:
            try:
                plans.append(RTPlanParser(f).parse())
            except Exception:
                continue
        self._run_batch(plans)

    def load_demo_batch(self):
        import random
        plans = [ds.generate_synthetic_plan(seed=random.randint(0, 99999),
                                            complexity_level=random.choice(["simple", "complex", "random"]))
                for _ in range(10)]
        self._run_batch(plans)

    def _run_batch(self, plans):
        for widget in self.batch_scroll.winfo_children():
            widget.destroy()

        results = []
        for plan in plans:
            try:
                feats = cm.compute_plan_complexity(plan)
                rb = score_plan(feats)
                pred = self.predictor.predict(feats) if self.predictor.model else None
                results.append((plan, feats, rb, pred))
            except Exception:
                continue

        results.sort(key=lambda r: -r[2].total_score)

        for plan, feats, rb, pred in results:
            row = ctk.CTkFrame(self.batch_scroll, fg_color=theme.BG_INPUT, corner_radius=8)
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(row, text=plan.plan_label, font=theme.FONT_BODY, text_color=theme.TEXT_PRIMARY,
                        width=300, anchor="w").pack(side="left", padx=10, pady=10)
            ctk.CTkLabel(row, text=f"{rb.total_score:.0f}", font=theme.FONT_BODY_BOLD,
                        text_color=rb.risk_color, width=100, anchor="w").pack(side="left", padx=6)
            badge = ctk.CTkLabel(row, text=f"  {rb.risk_label}  ", font=theme.FONT_SMALL,
                                 fg_color=rb.risk_color, text_color="#FFFFFF", corner_radius=6)
            badge.pack(side="left", padx=6)
            pr_text = f"{pred['predicted_gamma_pass_rate']:.1f}%" if pred else "n/a"
            ctk.CTkLabel(row, text=pr_text, font=theme.FONT_BODY, text_color=theme.TEXT_SECONDARY,
                        width=100, anchor="w").pack(side="left", padx=6)
            rec = self._recommend_text(pred['predicted_gamma_pass_rate'] if pred else 100, rb.risk_label)
            ctk.CTkLabel(row, text=rec, font=theme.FONT_SMALL, text_color=theme.TEXT_MUTED,
                        width=340, anchor="w", wraplength=330, justify="left").pack(side="left", padx=10)

    # ================================================================
    #  PANE 3: TRAIN ON MY DATA
    # ================================================================
    def _build_train_pane(self):
        pane = ctk.CTkFrame(self.content, fg_color="transparent")
        self.panes["train"] = pane

        ctk.CTkLabel(pane, text="Train on My Institutional Data", font=theme.FONT_H1,
                    text_color=theme.TEXT_PRIMARY).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(pane,
                    text=("The bundled model is trained on synthetic data so the app works out of the box.\n"
                          "For clinically meaningful predictions, import a CSV of YOUR historical plans with "
                          "measured gamma pass rates. One row per plan."),
                    font=theme.FONT_BODY, text_color=theme.TEXT_SECONDARY, justify="left").pack(anchor="w", pady=(0, 18))

        card = Card(pane, title="Required CSV columns")
        card.pack(fill="x", pady=(0, 16))
        cols_text = ", ".join(FEATURE_COLUMNS) + ", gamma_pass_rate"
        box = ctk.CTkTextbox(card, height=70, fg_color=theme.BG_INPUT, font=theme.FONT_MONO,
                             text_color=theme.CYAN_DIM, corner_radius=8, border_width=0)
        box.pack(fill="x", padx=18, pady=(0, 14))
        box.insert("1.0", cols_text)
        box.configure(state="disabled")

        btn_row = ctk.CTkFrame(pane, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 16))
        ctk.CTkButton(btn_row, text="⬆  Import CSV & Retrain", command=self.import_training_csv,
                     fg_color=theme.CYAN, hover_color=theme.CYAN_DIM, text_color=theme.TEXT_ON_ACCENT,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=40).pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_row, text="↺  Reset to Synthetic Demo Model", command=self.reset_to_synthetic,
                     fg_color="transparent", border_width=1, border_color=theme.BORDER,
                     hover_color=theme.BG_INPUT, text_color=theme.TEXT_SECONDARY,
                     font=theme.FONT_BODY_BOLD, corner_radius=8, height=40).pack(side="left")

        results_card = Card(pane, title="Latest Training Report")
        results_card.pack(fill="both", expand=True)
        self.train_report_label = ctk.CTkLabel(results_card, text="No training run yet.", font=theme.FONT_MONO,
                                               text_color=theme.TEXT_SECONDARY, justify="left")
        self.train_report_label.pack(anchor="w", padx=18, pady=(0, 18))

    def import_training_csv(self):
        path = filedialog.askopenfilename(title="Select training CSV",
                                          filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            missing = [c for c in FEATURE_COLUMNS + ["gamma_pass_rate"] if c not in df.columns]
            if missing:
                messagebox.showerror("Missing columns", f"CSV is missing columns: {missing}")
                return
            report = self.predictor.train(df, source_label="institutional")
            self._update_train_report(report)
            self._poll_model_status()
            messagebox.showinfo("Training complete", "Model retrained on your institutional data.")
        except Exception as e:
            messagebox.showerror("Training failed", str(e))

    def reset_to_synthetic(self):
        df = ds.generate_training_dataset(n_samples=300, seed=42)
        report = self.predictor.train(df, source_label="synthetic")
        self._update_train_report(report)
        self._poll_model_status()

    def _update_train_report(self, report):
        text = (
            f"Trained on:        {report.trained_on}\n"
            f"Train / test size: {report.n_train} / {report.n_test}\n"
            f"Hold-out R²:       {report.r2}\n"
            f"Hold-out MAE:      {report.mae} percentage points\n"
            f"5-fold CV R²:      {report.cv_r2_mean} ± {report.cv_r2_std}\n\n"
            f"Interpretation: R² closer to 1.0 means the model explains more of the\n"
            f"variance in measured gamma pass rate. MAE is the average error, in\n"
            f"percentage points, on plans the model did not see during training."
        )
        self.train_report_label.configure(text=text)

    # ================================================================
    #  PANE 4: ABOUT / METHODOLOGY
    # ================================================================
    def _build_about_pane(self):
        pane = ctk.CTkFrame(self.content, fg_color="transparent")
        self.panes["about"] = pane

        ctk.CTkLabel(pane, text="Methodology & Limitations", font=theme.FONT_H1,
                    text_color=theme.TEXT_PRIMARY).pack(anchor="w", pady=(0, 14))

        scroll = ctk.CTkScrollableFrame(pane, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        sections = [
            ("What this tool does",
             "Extracts MLC leaf-sequence and MU/modulation features from an RTPLAN DICOM file "
             "and combines them two ways: (1) a transparent rule-based composite complexity "
             "score (0-100) using clinician-editable weights, and (2) a gradient-boosted "
             "regression model that predicts a numeric gamma pass rate with an uncertainty band."),
            ("Complexity metrics used",
             "Modulation Complexity Score (MCS), Leaf Sequence Variability (LSV) and Aperture "
             "Area Variability (AAV) follow the definitions published by McNiven et al. "
             "(Medical Physics, 2010). Mean leaf travel, small-aperture frequency, aperture "
             "edge/jaggedness, MU per control point, and gantry speed variability are "
             "additional established complexity indicators drawn from the broader plan-complexity "
             "literature (e.g. Younge et al., Masi et al., Park et al.)."),
            ("On the claim of accuracy",
             "No complexity-to-gamma-pass-rate model — published or otherwise — achieves 100% "
             "accuracy. Correlations in the literature are real but moderate (typical reported "
             "R² in the 0.3-0.7 range depending on delivery technique, detector, and gamma "
             "criteria), because gamma pass rate is also driven by machine-specific delivery "
             "accuracy, detector characteristics, and setup that plan features alone can't fully "
             "capture. This tool reports its own hold-out R² and MAE honestly on the Train pane, "
             "and ships with a synthetic demo model until you train it on your own institution's "
             "measured QA history."),
            ("Is this idea 'new'?",
             "Using MLC complexity metrics to flag plans likely to fail QA is an active area of "
             "published research; individual metrics like MCS are well established. What this "
             "tool adds is an integrated, locally-trainable, interpretable desktop application "
             "combining a rule-based screening score with a retrainable regression model and "
             "batch triage — not a claim that complexity-based QA prediction itself has never "
             "been studied before."),
            ("Recommended clinical use",
             "As a triage aid to prioritize which plans get more rigorous pre-treatment "
             "measurement, not as a replacement for measurement-based QA, and not as a sole "
             "basis for a go/no-go treatment decision. Always follow your institution's TG-218 "
             "(or local equivalent) QA policy."),
        ]

        for title, body in sections:
            card = Card(scroll, title=title)
            card.pack(fill="x", pady=8)
            ctk.CTkLabel(card, text=body, font=theme.FONT_BODY, text_color=theme.TEXT_SECONDARY,
                        wraplength=980, justify="left").pack(anchor="w", padx=18, pady=(0, 16))


def main():
    app = PlanComplexityApp()
    app.mainloop()


if __name__ == "__main__":
    main()
