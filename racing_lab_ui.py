"""Desktop interface for the racing benchmark lab."""
from dataclasses import asdict
from datetime import datetime
import csv
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from physics import AGILE, STANDARD, CarPhysics
from racing_lab import NEW_TRACKS, STARTS, run_experiment
from wall_contact import CollisionPhysics, DEFAULT_COLLISION

MODES = {
    "Test standard plans": "frozen",
    "Tune for selected cars": "tuned",
    "Compare standard and tuned": "compare",
}
CAR_FIELDS = (
    ("max_speed", "Top speed", "px/s · Speed cap on straights."),
    ("acceleration", "Acceleration", "px/s² · How quickly the car gains speed."),
    ("brake_power", "Braking", "px/s² · How quickly full braking slows the car."),
    ("friction", "Coasting drag", "px/s² · Speed lost with no throttle or brake."),
    ("grip", "Cornering grip", "px/s² · Higher values allow faster corners."),
    ("steering", "Steering limit", "degrees · Maximum front-wheel steering."),
    ("wheelbase", "Wheelbase", "px · Shorter wheelbase allows tighter turns."),
    ("length", "Body length", "px · Front to back, for wall clearance."),
    ("width", "Body width", "px · Side to side, for wall clearance."),
)


class RacingLab:
    def __init__(self, root):
        self.root = root
        self.events = Queue()
        self.stop = Event()
        self.output = None
        self.worker = None
        self.result_files = {}
        self.sort_directions = {}
        root.title("AI Racing Lab")
        root.geometry("1280x720")
        root.minsize(990, 640)
        root.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(root, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="AI Racing Lab", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(body, text="Compare the reference, clean AI, and wall-assisted AI under matched conditions.").pack(anchor="w", pady=(2, 12))
        panes = ttk.Panedwindow(body, orient="horizontal")
        panes.pack(fill="both", expand=True)
        settings = ttk.Notebook(panes, width=455)
        panes.add(settings, weight=0)
        report = ttk.Frame(panes, padding=(16, 4, 0, 4))
        panes.add(report, weight=1)

        self.track_vars = {}
        self.start_vars = {}
        self.setup_circuits(settings)
        self.setup_cars(settings)
        self.setup_starts(settings)
        self.setup_collision(settings)

        self.report_title = tk.StringVar(value="Benchmark results")
        ttk.Label(report, textvariable=self.report_title, font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(report, text="Lower lap time is better. More final gates means farther progress.\n"
                              "Click a header to sort. Select a test to replay or race its best run.",
                  justify="left").pack(anchor="w", pady=(4, 10))
        table = ttk.Frame(report)
        table.pack(fill="both", expand=True)
        cols = ("id", "track", "car", "driver", "laps", "best", "median", "gates", "crash", "skip", "hits")
        self.results = ttk.Treeview(table, columns=cols, show="headings", height=12)
        for key, title, width in zip(cols,
            ("Test ID", "Circuit", "Car", "Driver / plan", "Lap / starts", "Fastest lap", "Median lap",
             "Final gates", "Crashes", "Skipped", "Impacts"),
            (62, 135, 70, 185, 76, 80, 80, 80, 58, 60, 62)):
            self.results.heading(key, text=title, command=lambda column=key: self.sort(column))
            self.results.column(key, width=width, minwidth=40, stretch=False)
        self.results.grid(row=0, column=0, sticky="nsew")
        for side in ("vertical", "horizontal"):
            method = self.results.yview if side == "vertical" else self.results.xview
            bar = ttk.Scrollbar(table, orient=side, command=method)
            if side == "vertical":
                self.results.configure(yscrollcommand=bar.set)
                bar.grid(row=0, column=1, sticky="ns")
            else:
                self.results.configure(xscrollcommand=bar.set)
                bar.grid(row=1, column=0, sticky="ew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        actions = ttk.Frame(report, padding=(0,8,0,0))
        actions.pack(fill="x")
        self.watch_button = ttk.Button(actions, text="Watch best run", command=lambda: self.play(False),
                                       state="disabled")
        self.watch_button.pack(side="left")
        self.race_button = ttk.Button(actions, text="Race ghost", command=lambda: self.play(True),
                                      state="disabled")
        self.race_button.pack(side="left", padx=6)
        self.load_button = ttk.Button(actions, text="Open saved benchmark", command=self.load_results)
        self.load_button.pack(side="left")
        self.results.bind("<<TreeviewSelect>>", lambda event: self.update_actions())
        self.results.bind("<Double-1>", lambda event: self.play(False) if self.results.identify_row(event.y) else None)

        footer = ttk.Frame(body, padding=(0, 12, 0, 0))
        footer.pack(fill="x")
        self.run_button = ttk.Button(footer, text="Run benchmark", command=self.start)
        self.run_button.pack(side="left")
        self.stop_button = ttk.Button(footer, text="Stop", command=self.request_stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.open_button = ttk.Button(footer, text="Open results folder", command=self.open_results,
                                      state="disabled")
        self.open_button.pack(side="left")
        self.progress = ttk.Progressbar(footer, length=155)
        self.progress.pack(side="right")
        self.status = tk.StringVar(value="Ready. The default test uses generated circuit 923 and five standing starts.")
        ttk.Label(body, textvariable=self.status, wraplength=900).pack(anchor="w", pady=(8, 0))
        root.after(100, self.poll)

    @staticmethod
    def tab(notebook, name):
        panel = ttk.Frame(notebook, padding=12)
        notebook.add(panel, text=name)
        return panel

    @staticmethod
    def help(panel, text):
        ttk.Label(panel, text=text, wraplength=415, justify="left").pack(anchor="w", pady=(3, 8))

    def setup_circuits(self, notebook):
        panel = self.tab(notebook, "Circuits and method")
        self.test_name = tk.StringVar(value="Racing benchmark")
        self.field(panel, "Benchmark name", self.test_name, "A short description of what you are testing. Saved in every result.")
        self.help(panel, "Choose any named tracks. These use the enlarged layouts from the racing simulator.")
        tracks = ttk.Frame(panel)
        tracks.pack(fill="x", pady=(0, 6))
        for i, (key, layout) in enumerate(NEW_TRACKS.items()):
            var = tk.BooleanVar()
            self.track_vars[key] = var
            ttk.Checkbutton(tracks, text=layout.title, variable=var).grid(row=i//2, column=i%2, sticky="w")
        self.seeds = tk.StringVar(value="923")
        self.field(panel, "Generated circuits", self.seeds, "Comma-separated seed numbers. A seed recreates the same track.")
        self.mode = tk.StringVar(value=next(iter(MODES)))
        ttk.Label(panel, text="Testing method").pack(anchor="w")
        ttk.Combobox(panel, textvariable=self.mode, values=list(MODES), state="readonly",
                     width=28).pack(anchor="w")
        self.help(panel, "Test reuses plans built for the standard car. Tune searches for plans suited to each chosen car. Compare runs both. Tuning uses separate rolling starts.")
        self.duration = tk.StringVar(value="30")
        self.field(panel, "Time limit (seconds)", self.duration, "Same deadline for each attempt. Increase it for slower cars or longer circuits.")
        self.generations = tk.StringVar(value="3")
        self.field(panel, "Tuning rounds", self.generations, "Only used in Tune or Compare. Each round tries six candidates per planner.")

    def field(self, panel, label, variable, tip):
        row = ttk.Frame(panel)
        row.pack(anchor="w", fill="x")
        ttk.Label(row, text=label, width=23).pack(side="left")
        ttk.Entry(row, textvariable=variable, width=18).pack(side="left")
        self.help(panel, tip)

    def setup_cars(self, notebook):
        panel = self.tab(notebook, "Cars")
        self.standard = tk.BooleanVar(value=True)
        self.custom = tk.BooleanVar()
        ttk.Checkbutton(panel, text="Include standard car", variable=self.standard).pack(anchor="w")
        ttk.Checkbutton(panel, text="Include custom car", variable=self.custom).pack(anchor="w")
        self.help(panel, "Check both to compare the stock car against your settings on identical starts.")
        form = ttk.Frame(panel)
        form.pack(fill="x")
        self.car_fields = {}
        for i, (key, name, tip) in enumerate(CAR_FIELDS):
            var = tk.StringVar(value=str(getattr(STANDARD, key)))
            self.car_fields[key] = var
            ttk.Label(form, text=name).grid(row=i, column=0, sticky="w", pady=3)
            ttk.Entry(form, textvariable=var, width=8).grid(row=i, column=1, padx=6, sticky="w")
            ttk.Label(form, text=tip, wraplength=225).grid(row=i, column=2, sticky="w")
        presets = ttk.Frame(panel)
        presets.pack(anchor="w", pady=10)
        ttk.Button(presets, text="Load agile preset", command=lambda: self.preset(AGILE)).pack(side="left")
        ttk.Button(presets, text="Reset to standard", command=lambda: self.preset(STANDARD)).pack(side="left", padx=6)

    def preset(self, physics):
        self.custom.set(True)
        for key, value in asdict(physics).items():
            self.car_fields[key].set(str(value))

    def setup_starts(self, notebook):
        panel = self.tab(notebook, "Starting positions")
        self.help(panel, "All starts are at the start line. Pick several to see whether a driver handles a less tidy launch.")
        for name in STARTS:
            var = tk.BooleanVar(value=not name.startswith("Rolling"))
            self.start_vars[name] = var
            ttk.Checkbutton(panel, text=name, variable=var).pack(anchor="w", pady=1)
        self.extra = tk.BooleanVar()
        ttk.Checkbutton(panel, text="Add a custom start", variable=self.extra).pack(anchor="w", pady=(10, 3))
        self.extra_values = [tk.StringVar(value="0") for _ in range(3)]
        for label, var, tip in zip(("Heading offset (°)", "Side offset (px)", "Starting speed (px/s)"),
            self.extra_values,
            ("Turn the car before release. Use -30 to 30 degrees.",
             "Shift across the track. Use -50 to 50 px. Zero is the center.",
             "Use zero for a standing start. Use a value below the car's top speed.")):
            self.field(panel, label, var, tip)

    def setup_collision(self, notebook):
        panel = self.tab(notebook, "Collisions")
        self.help(panel, "These settings apply to the wall-assisted driver and its ghost race. "
                         "The clean driver and reference still end a run on wall contact.")
        self.collision_fields = {}
        for key, name, tip in (
            ("restitution", "Wall bounce", "0–1. Zero absorbs the rebound. Higher values bounce farther."),
            ("friction", "Wall friction", "0–2. Higher values slow the car more while scraping a wall."),
            ("slip_decay", "Sliding damping", "0–60 per second. Higher values settle sideways sliding faster."),
            ("spin_decay", "Spin damping", "0–60 per second. Higher values settle impact rotation faster."),
        ):
            var = tk.StringVar(value=str(getattr(DEFAULT_COLLISION,key)))
            self.collision_fields[key] = var
            self.field(panel, name, var, tip)
        ttk.Button(panel, text="Restore default wall settings", command=self.reset_collision).pack(anchor="w")
        self.help(panel, "Standard plans keep their original wall assumptions. Tuned plans are trained "
                         "with the settings here. Use a new benchmark name for each collision setup.")

    def reset_collision(self):
        for key, val in asdict(DEFAULT_COLLISION).items():
            self.collision_fields[key].set(str(val))

    def configuration(self):
        tracks = [key for key, enabled in self.track_vars.items() if enabled.get()]
        tracks += list(dict.fromkeys(int(s.strip()) for s in self.seeds.get().split(",") if s.strip()))
        if not tracks or any(isinstance(s, int) and not 0 <= s < 2**32 for s in tracks):
            raise ValueError("Choose a named circuit or enter seeds from 0 to 4,294,967,295.")
        cars = [("Standard", STANDARD)] if self.standard.get() else []
        if self.custom.get():
            values = {key: (int if key in ("length", "width") else float)(var.get())
                      for key, var in self.car_fields.items()}
            cars.append(("Custom", CarPhysics(**values)))
        if not cars:
            raise ValueError("Select the standard car, custom car, or both.")
        starts = [(name, STARTS[name]) for name, enabled in self.start_vars.items() if enabled.get()]
        if self.extra.get():
            heading, offset, speed = (float(v.get()) for v in self.extra_values)
            if not (-30 <= heading <= 30 and -50 <= offset <= 50 and 0 <= speed <= 1200):
                raise ValueError("Custom starts allow ±30 degrees, ±50 px and speed from 0 to 1200 px/s.")
            starts.append(("Custom start", (heading, offset, speed)))
        if not starts:
            raise ValueError("Select at least one starting position.")
        duration, rounds = float(self.duration.get()), int(self.generations.get())
        if not 5 <= duration <= 120 or not 1 <= rounds <= 20:
            raise ValueError("Use 5 to 120 seconds per run and 1 to 20 tuning rounds.")
        return tracks, cars, starts, duration, MODES[self.mode.get()], rounds

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            config = self.configuration()
            collision = CollisionPhysics(**{key: float(var.get()) for key,var in self.collision_fields.items()})
            name = self.test_name.get().strip()
            if not name or len(name) > 80:
                raise ValueError("Enter a benchmark name from 1 to 80 characters.")
        except ValueError as error:
            messagebox.showerror("Check your settings", str(error), parent=self.root)
            return
        self.clear_results()
        self.report_title.set(name)
        self.stop.clear()
        self.output = None
        self.progress.configure(value=0)
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.load_button.configure(state="disabled")
        self.status.set("Preparing the experiment…")
        out = Path(__file__).resolve().parent/"results"/"racing_lab"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        def worker():
            try:
                run_experiment(*config, out, lambda key, value: self.events.put((key,value)), self.stop,
                               test_name=name, collision=collision)
            except Exception as error:
                self.events.put(("error", str(error)))
            else:
                self.events.put(("done", self.stop.is_set()))

        self.worker = Thread(target=worker, daemon=True)
        self.worker.start()

    def request_stop(self):
        self.stop.set()
        self.status.set("Stopping after the current run or plan search. Completed runs will be saved.")
        self.stop_button.configure(state="disabled")

    def close(self):
        if self.worker and self.worker.is_alive():
            self.request_stop()
            return
        self.root.destroy()

    def clear_results(self):
        self.results.delete(*self.results.get_children())
        self.result_files.clear()
        self.update_actions()

    def add_summary(self, value):
        def lap(key):
            seconds = value.get(key)
            return "—" if seconds in (None, "") else f"{float(seconds):.3f} s"

        gates = value["median_final_gates"]
        item = self.results.insert("", "end", values=(
            value.get("test_id", ""), value["track"], value["car"], value["driver"],
            f'{value["completed_lap"]} / {value["starts"]}', lap("fastest_lap_s"),
            lap("median_best_lap_s"), "—" if gates in (None, "") else f"{float(gates):g}",
            value["crashes"], value["skipped"], value["wall_impacts"]))
        self.result_files[item] = value.get("replay")

    def sort(self, column):
        numeric = {"laps","best","median","gates","crash","skip","hits"}
        descending = self.sort_directions.get(column, False)
        valid, missing = [], []
        for item in self.results.get_children():
            value = self.results.set(item, column)
            if value in ("", "—"):
                missing.append(item)
            else:
                key = float(value.split()[0]) if column in numeric else value.casefold()
                valid.append((key, item))
        order = [item for _,item in sorted(valid, key=lambda row: row[0], reverse=descending)]
        for i, item in enumerate(order + missing):
            self.results.move(item, "", i)
        self.sort_directions[column] = not descending

    def selected_tape(self):
        selected = self.results.selection()
        name = self.result_files.get(selected[0]) if selected else None
        if self.output and name and name == Path(name).name and name.endswith(".json"):
            path = self.output/name
            if path.is_file():
                return path
        return None

    def update_actions(self):
        state = "normal" if self.selected_tape() else "disabled"
        self.watch_button.configure(state=state)
        self.race_button.configure(state=state)

    def play(self, race):
        path = self.selected_tape()
        if path:
            script = Path(__file__).with_name("racing_lab_replay.py")
            subprocess.Popen([sys.executable, str(script), str(path), * (["--race"] if race else [])])

    def load_results(self):
        folder = filedialog.askdirectory(parent=self.root, title="Choose a saved benchmark folder",
                                         initialdir=Path(__file__).resolve().parent/"results"/"racing_lab")
        if not folder:
            return
        path = Path(folder)
        try:
            with (path/"summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            required = {"track","car","driver","completed_lap","starts","median_final_gates",
                        "crashes","skipped","wall_impacts"}
            if not rows or not required <= rows[0].keys():
                raise ValueError("The folder does not contain a racing lab summary.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open benchmark", str(error), parent=self.root)
            return
        self.clear_results()
        self.output = path.resolve()
        self.report_title.set(rows[0].get("test", path.name))
        for row in rows:
            self.add_summary(row)
        self.open_button.configure(state="normal")
        self.status.set("Saved benchmark loaded. Select a row to watch or race a recorded run.")

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status" and not self.stop.is_set():
                    self.status.set(value)
                elif kind == "progress":
                    done, total = value
                    self.progress.configure(maximum=total, value=done)
                elif kind == "summary":
                    self.add_summary(value)
                elif kind == "saved":
                    self.output = value
                    self.open_button.configure(state="normal")
                    self.update_actions()
                elif kind in {"done", "error"}:
                    self.run_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.load_button.configure(state="normal")
                    if kind == "error":
                        self.status.set(f"Experiment ended early. {value}")
                    else:
                        self.status.set("Stopped. Partial results saved." if value else
                                        "Benchmark complete. Open the results folder for detailed runs and settings.")
        except Empty:
            pass
        self.root.after(100, self.poll)

    def open_results(self):
        if self.output:
            if os.name == "nt":
                os.startfile(self.output)
            else:
                webbrowser.open(self.output.as_uri())


def main():
    root = tk.Tk()
    RacingLab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
