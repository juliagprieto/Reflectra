# workers/fitting_worker.py
from PyQt5.QtCore import QObject, pyqtSignal
from scipy.optimize import curve_fit


class FittingWorker(QObject):
    finished = pyqtSignal(object)  # will emit {"popt": ..., "pcov": ..., "y_fit": ...}
    error = pyqtSignal(str)

    def __init__(self, model, wl, y_exp, p0, bounds):
        super().__init__()
        self.model = model
        self.wl = wl
        self.y_exp = y_exp
        self.p0 = p0
        self.bounds = bounds

    def run(self):
        try:
            popt, pcov = curve_fit(
                self.model,
                self.wl,
                self.y_exp,
                p0=self.p0,
                bounds=self.bounds,
                maxfev=10000,
            )

            y_fit = self.model(self.wl, *popt)

            self.finished.emit({"popt": popt, "pcov": pcov, "y_fit": y_fit})

        except Exception as e:
            self.error.emit(str(e))
