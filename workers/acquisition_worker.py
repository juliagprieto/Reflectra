from PyQt5.QtCore import QThread, pyqtSignal
import numpy as np
import sys
from System import Double, Int16, Nullable, Array


class WorkerThread_Acquire(QThread):
    """
    Thread that performs spectral acquisition in background.
    UI is updated only via signals (thread-safe).
    """

    start_timer_progress = pyqtSignal(int)
    emit_spectrum = pyqtSignal(np.ndarray, np.ndarray, str)
    sig_message_stop = pyqtSignal(str, str)
    sig_message_error = pyqtSignal(str, str)

    def __init__(
        self, spectrometer_controller, min_wav, max_wav, integration_time, type_data
    ):
        super().__init__()

        # Store only values, **never UI widgets**
        self.spec = spectrometer_controller
        self.type_data = type_data

        # Read values safely before thread starts
        self.min_wav = float(min_wav.text())
        self.max_wav = float(max_wav.text())
        self.integration_time = float(integration_time)

        # Stop flag
        self._stop = False

        # Thorlabs hardware constants
        self.N_PIXELS = 3648

    # ----------------------------------------------------------------------
    # Thread lifecycle
    # ----------------------------------------------------------------------
    def run(self):
        """Main acquisition procedure."""

        # Configure integration time
        try:
            self._configure_spectrometer()
        except Exception as e:
            self.sig_message_error.emit("Error", f"Cannot configure spectrometer:\n{e}")
            return

        # Decide iteration count
        if self.type_data in ("data", "reference"):
            iterations = 1
        elif self.type_data == "live":
            iterations = -1  # infinite until stop()
        else:
            self.sig_message_error.emit("Error", "Invalid acquisition type.")
            return

        # Acquisition loop
        count = 0
        while iterations < 0 or count < iterations:
            # Trigger progress bar
            self.start_timer_progress.emit(1)

            try:
                wavelengths, intensities = self._acquire_single_spectrum()
            except Exception as e:
                self.sig_message_error.emit("Error", f"Acquisition failed:\n{e}")
                break

            # Send spectrum back to main thread
            self.emit_spectrum.emit(wavelengths, intensities, self.type_data)

            if self._stop:
                self.sig_message_stop.emit("Message", "Acquisition Stopped!")
                break

            count += 1

    # ----------------------------------------------------------------------
    # Spectrometer helpers
    # ----------------------------------------------------------------------
    def _configure_spectrometer(self):
        """Set integration time on the spectrometer."""
        from System import Double

        integration = Double(self.integration_time)
        self.spec.set_integration_time(integration)

    def _acquire_single_spectrum(self):
        """Acquire exactly one spectrum from the Thorlabs CCS device."""

        # 1) Get wavelengths — no parameters
        wavelengths = self.spec.acquire_wavelengths()

        # 2) Start scan + get intensity — no parameters
        intensities = self.spec.acquire_intensity()

        return wavelengths, intensities

    # ----------------------------------------------------------------------
    # Stop management
    # ----------------------------------------------------------------------
    def stop(self):
        """Signal the thread to stop after current acquisition."""
        self._stop = True
