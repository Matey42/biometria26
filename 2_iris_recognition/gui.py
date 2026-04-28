"""Tkinter GUI for the iris recognition pipeline.

Single comparison view: image A vs image B side by side. Every pipeline
stage (original, pupil binary, iris binary, detected circles, unwrap,
iris code, diagnostics) is shown for both images, and each image keeps
its own segmentation/encoding parameters so they can be tuned
independently. The Hamming-distance threshold is the only shared
parameter, since it controls the verdict.

On load each image is auto-tuned: a small grid search over X_P / X_I
picks the pair that produces the most plausible pupil/iris circles.
Manual edits to any parameter do not recompute on their own — the user
clicks the column's Recompute button (or Recompute both in the toolbar)
when they want to apply changes.
"""

from __future__ import annotations

from pathlib import Path
from tkinter import (
    Tk, Canvas, Menu, filedialog, messagebox, ttk,
    StringVar, DoubleVar, IntVar,
)

import cv2
import numpy as np
from PIL import Image, ImageTk

import iris_recognition as ir


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

BG_MAIN    = "#1b1d23"
BG_PANEL   = "#23262e"
BG_CARD    = "#2c2f38"
BG_HOVER   = "#373a44"
FG_TEXT    = "#e6e8eb"
FG_DIM     = "#9aa0a6"
FG_HEAD    = "#ffffff"
ACCENT     = "#4fc3f7"
ACCENT_OK  = "#69d886"
ACCENT_BAD = "#ef6b6b"
BORDER     = "#3a3d47"

FONT_BODY  = ("Segoe UI", 10)
FONT_BOLD  = ("Segoe UI", 10, "bold")
FONT_HEAD  = ("Segoe UI", 13, "bold")
FONT_HUGE  = ("Segoe UI", 18, "bold")
FONT_MONO  = ("Consolas", 9)

THUMB_PAIR    = (300, 300)
UNWRAP_W_HALF = 360
CODE_ROW_H    = 10


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def to_photo(arr: np.ndarray | None, size: tuple[int, int] | None = None) -> ImageTk.PhotoImage | None:
    if arr is None:
        return None
    if arr.ndim == 2:
        img = Image.fromarray(arr, mode="L").convert("RGB")
    else:
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    if size is not None:
        img.thumbnail(size, Image.LANCZOS)
    return ImageTk.PhotoImage(img)


def code_image(code: ir.IrisCode, width: int = 720) -> np.ndarray:
    bits = code.bits.reshape(code.shape)
    mask = code.mask.reshape(code.shape)
    rgb = np.zeros((*bits.shape, 3), dtype=np.uint8)
    on = bits.astype(bool)
    rgb[on] = (230, 230, 230)
    rgb[mask == 0] = (90, 25, 25)
    h, w = rgb.shape[:2]
    scale_w = max(1, width // w)
    return np.repeat(np.repeat(rgb, CODE_ROW_H, axis=0), scale_w, axis=1)


def overlay_circles(seg: ir.SegmentationResult) -> np.ndarray:
    canvas = cv2.cvtColor(seg.gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(canvas, (seg.iris.cx, seg.iris.cy), seg.iris.r, (80, 80, 245), 2)
    cv2.circle(canvas, (seg.pupil.cx, seg.pupil.cy), seg.pupil.r, (90, 220, 130), 2)
    cv2.drawMarker(canvas, (seg.pupil.cx, seg.pupil.cy),
                   (240, 180, 80), cv2.MARKER_CROSS, 12, 2)
    return canvas


# ---------------------------------------------------------------------------
# Scrollable container
# ---------------------------------------------------------------------------

class ScrollFrame(ttk.Frame):
    """A frame whose contents scroll vertically with the mouse wheel."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.canvas = Canvas(self, borderwidth=0, highlightthickness=0,
                             background=BG_MAIN)
        self.vbar = ttk.Scrollbar(self, orient="vertical",
                                  command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, style="Body.TFrame")
        self._win = self.canvas.create_window((0, 0), window=self.body,
                                              anchor="nw")
        self.body.bind("<Configure>",
                       lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfig(self._win, width=e.width))
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _e):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _e):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_wheel(self, e):
        self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")


# ---------------------------------------------------------------------------
# Reusable widgets
# ---------------------------------------------------------------------------

class ImageCard(ttk.Frame):
    """Titled image tile."""

    def __init__(self, parent, title: str, subtitle: str = ""):
        super().__init__(parent, style="Card.TFrame", padding=10)
        self.title_lbl = ttk.Label(self, text=title, style="CardTitle.TLabel")
        self.title_lbl.pack(anchor="w")
        self.sub_lbl = ttk.Label(self, text=subtitle, style="CardSub.TLabel")
        self.sub_lbl.pack(anchor="w", pady=(0, 6))
        self.image_lbl = ttk.Label(self, style="Card.TLabel")
        self.image_lbl.pack()
        self._photo: ImageTk.PhotoImage | None = None

    def set_image(self, arr: np.ndarray | None, size: tuple[int, int] | None = None):
        photo = to_photo(arr, size)
        self._photo = photo
        self.image_lbl.configure(image=photo if photo else "")

    def set_subtitle(self, text: str):
        self.sub_lbl.configure(text=text)


# ---------------------------------------------------------------------------
# Per-image state
# ---------------------------------------------------------------------------

class SideState:
    """Everything tied to one image slot (A or B)."""

    def __init__(self, tag: str):
        self.tag = tag
        self.image: np.ndarray | None = None
        self.path: Path | None = None
        self.seg: ir.SegmentationResult | None = None
        self.code: ir.IrisCode | None = None
        # Per-image segmentation / encoding parameters.
        self.xp      = DoubleVar(value=3.0)
        self.xi      = DoubleVar(value=1.4)
        self.freq    = DoubleVar(value=0.10)
        self.bands   = IntVar(value=8)
        self.samples = IntVar(value=64)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

class IrisApp:

    def __init__(self, root: Tk) -> None:
        self.root = root
        root.title("Iris Recognition Studio — BIO 2026 Projekt 2")
        root.geometry("1480x960")
        root.minsize(1200, 760)
        root.configure(background=BG_MAIN)
        self._setup_styles()

        self.side_a = SideState("A")
        self.side_b = SideState("B")
        self.threshold = DoubleVar(value=0.35)
        self.status = StringVar(
            value="Ready. Load image A and image B — parameters are auto-tuned per image.")

        self._build_menu()
        self._build_toolbar()
        self._build_main_view()
        self._build_statusbar()

    # ----------------------------------------------------------------
    # Styling
    # ----------------------------------------------------------------
    def _setup_styles(self) -> None:
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except Exception:
            pass

        s.configure(".", background=BG_MAIN, foreground=FG_TEXT, font=FONT_BODY)
        s.configure("TFrame", background=BG_MAIN)
        s.configure("Body.TFrame", background=BG_MAIN)
        s.configure("Panel.TFrame", background=BG_PANEL)
        s.configure("Card.TFrame", background=BG_CARD, relief="flat")
        s.configure("TLabel", background=BG_MAIN, foreground=FG_TEXT, font=FONT_BODY)
        s.configure("Panel.TLabel", background=BG_PANEL, foreground=FG_TEXT)
        s.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT)
        s.configure("CardTitle.TLabel", background=BG_CARD,
                    foreground=FG_HEAD, font=FONT_BOLD)
        s.configure("CardSub.TLabel", background=BG_CARD,
                    foreground=FG_DIM, font=("Segoe UI", 9))
        s.configure("Heading.TLabel", font=FONT_HEAD, foreground=FG_HEAD)
        s.configure("Section.TLabel", font=("Segoe UI", 11, "bold"),
                    foreground=ACCENT)
        s.configure("Dim.TLabel", foreground=FG_DIM, font=("Segoe UI", 9))
        s.configure("Result.TLabel", font=FONT_HUGE, foreground=ACCENT,
                    background=BG_CARD)
        s.configure("ResultOK.TLabel", font=FONT_HUGE, foreground=ACCENT_OK,
                    background=BG_CARD)
        s.configure("ResultBad.TLabel", font=FONT_HUGE, foreground=ACCENT_BAD,
                    background=BG_CARD)
        s.configure("Status.TLabel", background=BG_PANEL,
                    foreground=FG_DIM, padding=6)
        s.configure("Mono.TLabel", font=FONT_MONO, foreground=FG_DIM)

        s.configure("Accent.TButton",
                    background=ACCENT, foreground="#0a1116",
                    font=FONT_BOLD, padding=(14, 7), borderwidth=0)
        s.map("Accent.TButton",
              background=[("active", "#7fd5f5"), ("pressed", "#3aa6d4")])
        s.configure("Ghost.TButton",
                    background=BG_CARD, foreground=FG_TEXT,
                    padding=(12, 6), borderwidth=0)
        s.map("Ghost.TButton",
              background=[("active", BG_HOVER), ("pressed", BG_HOVER)])

        s.configure("TLabelframe", background=BG_PANEL, borderwidth=0)
        s.configure("TLabelframe.Label", background=BG_PANEL,
                    foreground=ACCENT, font=FONT_BOLD)

        s.configure("Param.TFrame", background=BG_PANEL)
        s.configure("Param.TLabel", background=BG_PANEL, foreground=FG_DIM,
                    font=("Segoe UI", 9))
        s.configure("TSpinbox",
                    fieldbackground=BG_CARD, background=BG_CARD,
                    foreground=FG_TEXT, arrowcolor=ACCENT,
                    borderwidth=0, insertcolor=FG_TEXT, padding=4)
        s.configure("TScrollbar",
                    background=BG_PANEL, troughcolor=BG_MAIN,
                    bordercolor=BG_MAIN, arrowcolor=FG_DIM)

    # ----------------------------------------------------------------
    # Layout
    # ----------------------------------------------------------------
    def _build_menu(self) -> None:
        m = Menu(self.root, tearoff=0, bg=BG_PANEL, fg=FG_TEXT,
                 activebackground=ACCENT, activeforeground="#0a1116")
        file_menu = Menu(m, tearoff=0, bg=BG_PANEL, fg=FG_TEXT,
                         activebackground=ACCENT, activeforeground="#0a1116")
        file_menu.add_command(label="Open image A...",
                              command=lambda: self._load("A"))
        file_menu.add_command(label="Open image B...",
                              command=lambda: self._load("B"))
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.destroy)
        m.add_cascade(label="File", menu=file_menu)

        help_menu = Menu(m, tearoff=0, bg=BG_PANEL, fg=FG_TEXT,
                         activebackground=ACCENT, activeforeground="#0a1116")
        help_menu.add_command(label="About", command=self._about)
        m.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=m)

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, style="Panel.TFrame", padding=(16, 10))
        bar.pack(side="top", fill="x")
        ttk.Label(bar, text="Iris Recognition Studio",
                  background=BG_PANEL, font=FONT_HEAD,
                  foreground=FG_HEAD).pack(side="left")
        ttk.Label(bar, text="  Daugman pipeline · MMU-ready",
                  background=BG_PANEL, foreground=FG_DIM).pack(side="left")

        ttk.Button(bar, text="Open A", style="Accent.TButton",
                   command=lambda: self._load("A")).pack(side="right", padx=4)
        ttk.Button(bar, text="Open B", style="Ghost.TButton",
                   command=lambda: self._load("B")).pack(side="right", padx=4)

    def _build_main_view(self) -> None:
        # Whole compare view is scrollable as one piece — verdict band
        # included, so a wide window still feels coherent.
        scroller = ScrollFrame(self.root)
        scroller.pack(side="top", fill="both", expand=True, padx=12, pady=12)
        root = scroller.body

        # Header
        header = ttk.Frame(root, padding=(6, 6, 6, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Side-by-side comparison",
                  style="Heading.TLabel").pack(side="left")
        ttk.Label(header,
                  text="Load image A and image B; tune their parameters independently. "
                       "A match scores below the Hamming-distance threshold.",
                  style="Dim.TLabel").pack(side="left", padx=12)

        # Verdict band + global threshold control
        verdict_box = ttk.Frame(root, style="Card.TFrame", padding=18)
        verdict_box.pack(fill="x", padx=6, pady=(0, 12))
        self.verdict_label = StringVar(value="Load images to compute the Hamming distance")
        self.verdict_widget = ttk.Label(
            verdict_box, textvariable=self.verdict_label,
            style="Result.TLabel", background=BG_CARD)
        self.verdict_widget.pack(anchor="w")
        self.verdict_detail = StringVar(value="")
        ttk.Label(verdict_box, textvariable=self.verdict_detail,
                  style="CardSub.TLabel", background=BG_CARD).pack(anchor="w", pady=(4, 0))

        controls = ttk.Frame(verdict_box, style="Card.TFrame")
        controls.pack(anchor="w", pady=(10, 0), fill="x")
        ttk.Label(controls, text="HD threshold", style="CardSub.TLabel",
                  background=BG_CARD).pack(side="left")
        thr_spin = ttk.Spinbox(controls, from_=0.25, to=0.5, increment=0.01,
                               textvariable=self.threshold, width=8,
                               command=self._render_verdict)
        thr_spin.pack(side="left", padx=(8, 0))
        thr_spin.bind("<Return>",   lambda _e: self._render_verdict())
        thr_spin.bind("<FocusOut>", lambda _e: self._render_verdict())

        ttk.Button(controls, text="Recompute", style="Accent.TButton",
                   command=self.recompute_all).pack(side="right")

        # Two columns side-by-side
        cols = ttk.Frame(root, padding=(6, 0))
        cols.pack(fill="both", expand=True)
        cols.grid_columnconfigure(0, weight=1, uniform="col")
        cols.grid_columnconfigure(1, weight=1, uniform="col")

        self.cmp_a_widgets = self._build_compare_column(cols, self.side_a, column=0)
        self.cmp_b_widgets = self._build_compare_column(cols, self.side_b, column=1)

    def _build_compare_column(self, parent, side: SideState, column: int) -> dict:
        col = ttk.LabelFrame(parent, text=f"  Image {side.tag}  ", padding=12)
        col.grid(row=0, column=column, padx=6, sticky="nsew")

        name_var = StringVar(value=f"(no image {side.tag} loaded)")
        row = ttk.Frame(col, style="Panel.TFrame")
        row.pack(fill="x", pady=(0, 8))
        ttk.Button(row, text=f"Load image {side.tag}", style="Ghost.TButton",
                   command=lambda t=side.tag: self._load(t)).pack(side="left")
        ttk.Label(row, textvariable=name_var, style="Dim.TLabel",
                  background=BG_PANEL).pack(side="left", padx=10)

        # Per-image parameters
        params = ttk.LabelFrame(col, text="  Parameters  ", padding=10)
        params.pack(fill="x", pady=(0, 10))
        self._build_param_block(params, side)

        # Pipeline stages
        orig_card = ImageCard(col, "1 · Original", "RGB input")
        orig_card.pack(anchor="w", pady=4)
        pup_card  = ImageCard(col, "2 · Pupil binary",
                              "P_P = P / X_P · close · open")
        pup_card.pack(anchor="w", pady=4)
        iris_card = ImageCard(col, "3 · Iris binary",
                              "P_I = P / X_I · close · open")
        iris_card.pack(anchor="w", pady=4)
        over_card = ImageCard(col, "4 · Detected circles",
                              "Green = pupil · Red = iris")
        over_card.pack(anchor="w", pady=4)
        unwrap_card = ImageCard(col, "5 · Daugman unwrap",
                                "Polar → cartesian (radial × angular)")
        unwrap_card.pack(anchor="w", pady=4)
        code_card = ImageCard(col, "6 · Iris code",
                              "White = 1 · Black = 0 · Dark red = masked")
        code_card.pack(anchor="w", pady=4)

        diag_var = StringVar(value="—")
        ttk.Label(col, textvariable=diag_var, style="Mono.TLabel",
                  background=BG_PANEL, justify="left").pack(anchor="w", pady=(8, 0))

        return dict(
            name=name_var, orig=orig_card, pup=pup_card, iris=iris_card,
            over=over_card, unwrap=unwrap_card, code=code_card, diag=diag_var,
        )

    def _build_param_block(self, parent, side: SideState) -> None:
        """Compact 3-column grid of per-image parameter spinboxes.

        Editing a spinbox does NOT trigger a recompute — the user must
        click the column's Recompute button to apply the change.
        """

        def add_field(label, var, frm, to, step, row, col):
            cell = ttk.Frame(parent, style="Panel.TFrame")
            cell.grid(row=row, column=col, padx=(0, 14), pady=2, sticky="w")
            ttk.Label(cell, text=label, style="Param.TLabel").pack(anchor="w")
            sp = ttk.Spinbox(cell, from_=frm, to=to, increment=step,
                             textvariable=var, width=8)
            sp.pack(anchor="w", pady=(2, 0))

        add_field("X_P  (pupil)",    side.xp,      1.5,  10.0, 0.1,  0, 0)
        add_field("X_I  (iris)",     side.xi,      1.05,  4.0, 0.05, 0, 1)
        add_field("f  (Gabor freq)", side.freq,    0.02,  0.5, 0.01, 0, 2)
        add_field("Bands",           side.bands,   2,    16,   1,    1, 0)
        add_field("Samples / band",  side.samples, 16,   256,  8,    1, 1)

        # Per-side action: only Auto-tune. The global Recompute lives in
        # the verdict band so a single click re-runs both columns and
        # refreshes the comparison.
        btn_row = ttk.Frame(parent, style="Panel.TFrame")
        btn_row.grid(row=2, column=0, columnspan=3, pady=(8, 0), sticky="w")
        ttk.Button(btn_row, text="Auto-tune", style="Ghost.TButton",
                   command=lambda s=side: self._autotune_and_recompute(s)
                   ).pack(side="left")

    def _build_statusbar(self) -> None:
        sep = ttk.Frame(self.root, height=1, style="Panel.TFrame")
        sep.pack(side="bottom", fill="x")
        ttk.Label(self.root, textvariable=self.status,
                  style="Status.TLabel").pack(side="bottom", fill="x")

    # ----------------------------------------------------------------
    # Actions
    # ----------------------------------------------------------------
    def _about(self) -> None:
        messagebox.showinfo(
            "About",
            "Iris Recognition Studio\n"
            "BIO 2026 Projekt 2 — Dr inż. Janusz Rafałko\n\n"
            "Daugman-style segmentation, rubber-sheet unwrap,\n"
            "Gabor iris code, Hamming-distance matching.",
        )

    def _side(self, slot: str) -> SideState:
        return self.side_a if slot == "A" else self.side_b

    def _widgets(self, slot: str) -> dict:
        return self.cmp_a_widgets if slot == "A" else self.cmp_b_widgets

    def _load(self, slot: str) -> None:
        path = filedialog.askopenfilename(
            title=f"Choose image {slot}",
            filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff"),
                       ("All files", "*.*")],
        )
        if not path:
            return
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Load failed", f"Could not open {path}")
            return
        p = Path(path)
        side = self._side(slot)
        side.image, side.path = img, p
        self._widgets(slot)["name"].set(f"{p.name}   ({img.shape[1]}×{img.shape[0]})")
        self.status.set(f"Loaded {slot}: {p.name} — auto-tuning…")
        self.root.update_idletasks()
        self._autotune_and_recompute(side)

    def recompute_all(self) -> None:
        for side in (self.side_a, self.side_b):
            if side.image is not None:
                self._recompute_side(side, render_verdict=False)
        self._render_verdict()

    # ----------------------------------------------------------------
    # Auto-tune
    # ----------------------------------------------------------------
    # Search grid for the two segmentation thresholds. The encoder
    # parameters (Gabor f, bands, samples) are kept at their defaults
    # because they don't depend on the individual image.
    _XP_CANDIDATES = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    _XI_CANDIDATES = (1.2, 1.3, 1.4, 1.5, 1.6, 1.8)

    @staticmethod
    def _segmentation_score(seg: ir.SegmentationResult,
                            gray: np.ndarray) -> float:
        """Heuristic quality of a segmentation in [0, 1].

        Combines pupil darkness, iris/pupil radius ratio, and how well
        centred the pupil is in the image. Zero means the segmentation
        is implausible (e.g. iris ≤ pupil).
        """
        h, w = gray.shape
        pupil, iris = seg.pupil, seg.iris

        if iris.r <= pupil.r + 4 or pupil.r < 5:
            return 0.0

        yy, xx = np.ogrid[:h, :w]
        pupil_mask = (xx - pupil.cx) ** 2 + (yy - pupil.cy) ** 2 <= pupil.r ** 2
        n_pupil = int(pupil_mask.sum())
        if n_pupil < 20:
            return 0.0
        pupil_mean = float(gray[pupil_mask].mean())
        # Real pupils are very dark; ~40 → great, ~120 → bad.
        dark_score = max(0.0, min(1.0, (120.0 - pupil_mean) / 80.0))

        ratio = iris.r / max(pupil.r, 1)
        if 2.0 <= ratio <= 4.5:
            ratio_score = 1.0
        elif 1.5 <= ratio < 2.0:
            ratio_score = (ratio - 1.5) / 0.5
        elif 4.5 < ratio <= 6.0:
            ratio_score = 1.0 - (ratio - 4.5) / 1.5
        else:
            ratio_score = 0.0

        cx_norm = abs(pupil.cx - w / 2) / max(w / 2, 1)
        cy_norm = abs(pupil.cy - h / 2) / max(h / 2, 1)
        center_score = max(0.0, 1.0 - max(cx_norm, cy_norm))

        return 0.55 * dark_score + 0.30 * ratio_score + 0.15 * center_score

    def _autotune(self, side: SideState) -> tuple[float, float, float] | None:
        """Find good (X_P, X_I) for `side.image`. Returns (xp, xi, score)
        or None if no image is loaded."""
        if side.image is None:
            return None
        gray = ir.IrisSegmenter.to_grayscale(side.image)

        best_score = -1.0
        best_xp, best_xi = 3.0, 1.4
        for xp in self._XP_CANDIDATES:
            for xi in self._XI_CANDIDATES:
                try:
                    seg = ir.segment(side.image, x_pupil=xp, x_iris=xi)
                except Exception:
                    continue
                score = self._segmentation_score(seg, gray)
                if score > best_score:
                    best_score = score
                    best_xp, best_xi = xp, xi

        side.xp.set(round(best_xp, 2))
        side.xi.set(round(best_xi, 2))
        return best_xp, best_xi, best_score

    def _autotune_and_recompute(self, side: SideState) -> None:
        result = self._autotune(side)
        if result is None:
            return
        xp, xi, score = result
        self.status.set(
            f"{side.tag}: auto-tuned X_P={xp:.2f}  X_I={xi:.2f}  "
            f"(quality={score:.2f}) — computing…")
        self.root.update_idletasks()
        self._recompute_side(side)

    def _recompute_side(self, side: SideState, render_verdict: bool = True) -> None:
        if side.image is None:
            return
        try:
            xp = float(side.xp.get())
            xi = float(side.xi.get())
            freq = float(side.freq.get())
            bands = int(side.bands.get())
            samples = int(side.samples.get())
        except Exception:
            return

        try:
            side.seg = ir.segment(side.image, x_pupil=xp, x_iris=xi)
            side.code = ir.encode_iris(
                side.seg.unwrapped, num_bands=bands,
                samples_per_band=samples, f=freq,
            )
        except Exception as exc:
            messagebox.showerror(f"Pipeline error ({side.tag})", str(exc))
            return

        self._render_column(side)
        if render_verdict:
            self._render_verdict()

        self.status.set(
            f"{side.tag}: X_P={xp:.2f}  X_I={xi:.2f}  f={freq:.3f}  "
            f"bands={bands}  samples={samples}  code={side.code.bits.size} bits"
        )

    # ----------------------------------------------------------------
    # Rendering
    # ----------------------------------------------------------------
    def _render_column(self, side: SideState) -> None:
        widgets = self._widgets(side.tag)
        seg, code, image = side.seg, side.code, side.image
        if seg is None or code is None or image is None:
            return

        widgets["orig"].set_image(image, THUMB_PAIR)
        widgets["pup"].set_image(seg.pupil_binary, THUMB_PAIR)
        widgets["iris"].set_image(seg.iris_binary, THUMB_PAIR)
        widgets["over"].set_image(overlay_circles(seg), THUMB_PAIR)

        unwrap = cv2.resize(
            seg.unwrapped,
            (UNWRAP_W_HALF, max(60, seg.unwrapped.shape[0] * 2)),
            interpolation=cv2.INTER_NEAREST,
        )
        widgets["unwrap"].set_image(unwrap)
        widgets["unwrap"].set_subtitle(
            f"{seg.unwrapped.shape[1]} angular × {seg.unwrapped.shape[0]} radial samples")

        widgets["code"].set_image(code_image(code, width=UNWRAP_W_HALF))
        widgets["code"].set_subtitle(
            f"{code.bits.size} bits total · {int(code.mask.sum())} unmasked")

        widgets["diag"].set(self._diag_text(seg, code))

    def _render_verdict(self) -> None:
        code_a, code_b = self.side_a.code, self.side_b.code
        if code_a is None or code_b is None:
            self.verdict_label.set("Load images A and B to compare")
            self.verdict_detail.set("")
            self.verdict_widget.configure(style="Result.TLabel")
            return
        d = ir.hamming_distance(code_a, code_b)
        try:
            threshold = float(self.threshold.get())
        except Exception:
            threshold = 0.35
        same = d < threshold
        if same:
            self.verdict_label.set(f"SAME EYE   ·   HD = {d:.4f}")
            self.verdict_widget.configure(style="ResultOK.TLabel")
        else:
            self.verdict_label.set(f"DIFFERENT EYES   ·   HD = {d:.4f}")
            self.verdict_widget.configure(style="ResultBad.TLabel")
        self.verdict_detail.set(
            f"Decision threshold = {threshold:.3f}. "
            f"Random pairs typically score ≈ 0.45–0.50, genuine pairs below 0.32."
        )

    def _diag_text(self, seg, code) -> str:
        return (
            f"pupil  centre=({seg.pupil.cx:>4},{seg.pupil.cy:>4})  r={seg.pupil.r}\n"
            f"iris   centre=({seg.iris.cx:>4},{seg.iris.cy:>4})  r={seg.iris.r}\n"
            f"code   {code.bits.size} bits   "
            f"valid={int(code.mask.sum())}   "
            f"shape={code.shape[0]}×{code.shape[1]}"
        )


# ---------------------------------------------------------------------------

def main() -> None:
    root = Tk()
    IrisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
