"""MPG Workbench results window (no console). Started by run.bat with pythonw.

Runs the same calculation as run_workbench.py in a background thread and
shows its output in a window. Errors are shown in the window and written to
out/last_error.txt, since pythonw has no console to print to.
"""
import io
import os
import queue
import sys
import threading
import traceback
import tkinter as tk
from tkinter import font as tkfont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        self.q.put(s)
        return len(s)


def worker(q):
    old = sys.stdout
    sys.stdout = QueueWriter(q)
    try:
        import run_workbench
        run_workbench.main([sys.argv[0]] + sys.argv[1:])
        q.put(("done", None))
    except Exception:
        err = traceback.format_exc()
        os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
        with open(os.path.join(HERE, "out", "last_error.txt"), "w") as f:
            f.write(err)
        q.put(("error", err))
    finally:
        sys.stdout = old


def main():
    root = tk.Tk()
    root.title("MPG Workbench")
    root.geometry("760x620")
    status = tk.StringVar(value="Working. The first run compiles the model and takes about a minute.")
    tk.Label(root, textvariable=status, anchor="w", padx=8, pady=6).pack(fill="x")
    mono = tkfont.Font(family="Consolas", size=10)
    txt = tk.Text(root, font=mono, wrap="none", padx=8, pady=4)
    sb = tk.Scrollbar(root, command=txt.yview)
    txt.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    txt.pack(fill="both", expand=True)

    q = queue.Queue()
    threading.Thread(target=worker, args=(q,), daemon=True).start()

    def poll():
        try:
            while True:
                item = q.get_nowait()
                if isinstance(item, tuple):
                    kind, payload = item
                    if kind == "done":
                        status.set("Done. CSV files are in the out folder.")
                    else:
                        status.set("Something went wrong; details below and in out/last_error.txt.")
                        txt.insert("end", "\n" + payload)
                    continue
                txt.insert("end", item)
                txt.see("end")
        except queue.Empty:
            pass
        root.after(100, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
