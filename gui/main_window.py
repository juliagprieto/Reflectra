# -*- coding: utf-8 -*-
import os
import numpy as np
import tkinter.filedialog as filedialog

# PyQt5 Imports
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets, uic
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFileDialog, QGraphicsLineItem
from PyQt5.QtGui import QPen, QColor

# SciPy Imports
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.signal import medfilt

# Local Application Imports
from hardware.spectrometer_controller import (
    SpectrometerController,
    SPECTROMETER_AVAILABLE,
    ERROR_MESSAGE,
)
from workers.acquisition_worker import WorkerThread_Acquire
from filmstack import ThinFilmStack

# Mutex for acquisition threads
mutex_stop = QtCore.QMutex()

# Path to UI file
UI_FILE = os.path.join(os.path.dirname(__file__), "reflectance_gui.ui")


class MainWindow(QtWidgets.QMainWindow):
    sig_stop_acquisition = QtCore.pyqtSignal()

    def __init__(self, *args, **kwargs):
        super(MainWindow, self).__init__(*args, **kwargs)
        uic.loadUi(UI_FILE, self)
        self.setWindowTitle("Reflectance Software")

        # Spectrometer controller
        self.spectrometer = SpectrometerController()

        # Check spectrometer drivers availability
        self.spectrometer_available = SPECTROMETER_AVAILABLE

        if not self.spectrometer_available:
            self.pushButton_Connect.setEnabled(False)
            self.error(
                "Spectrometer Driver Missing",
                f"The Thorlabs CCS driver could not be imported.\n\n"
                f"Reason:\n{ERROR_MESSAGE}\n\n"
                "Spectrometer functions are disabled, but the rest of the software will still work.",
            )

        # Initialize variables
        self._init_variables()

        # Setup plots
        self.format_plot()
        self.format_plot_0()

        # Initially hide layers and disable buttons
        self._hide_all_layers(True)
        self.enable_measure_buttons(False)
        self.hide_labels_open(True)

        # Connect UI signals to slots
        self._connect_buttons()
        self._connect_comboboxes()

    # ----------------------------------------------------------------------------------
    # 1. INITIALIZATION
    # ----------------------------------------------------------------------------------
    def _init_variables(self):
        """Initialize all necessary variables for the application."""
        N_PIX = 3648
        self.lambdas = np.zeros(N_PIX)
        self.ini_lambda = float(self.lineEdit_Min_Wavelength.text())
        self.fin_lambda = float(self.lineEdit_Max_Wavelength.text())
        self.exp_reflectance = np.zeros(N_PIX)
        self.exp_reflectance_corr = np.ones(N_PIX)

        # Acquisition & UI state
        self.step_thickness = 1
        self.data_acquired = []
        self.data_reference = []
        self.cont_clicks = 0
        self.lambdas_old = []
        self.vertical_lines = []

        # Layer management
        self.Modify_Layer_Number = 1
        self.Number_Layer = 1
        self.Numerical_Aperture = float(self.lineEdit_NA.text())

        # Flags
        self.flags = {
            "interval": False,  # A wavelength interval is selected
            "undo": False,  # Undo of wavelength zoom pending
            "reference": False,  # Reference spectrum exists (acquired or loaded)
            "reflected": False,  # Reflected spectrum exists (acquired or loaded)
            "reference_open": False,  # Reference loaded from file
            "reflected_open": False,  # Reflected loaded from file
            "plot": False,  # Something plotted
            "plot_ref": False,  # Reference plotted
            "corr_wav": False,  # Wavelength correction applied
            "event_enabled": False,  # Mouse selection enabled
        }

        # Refractive index splines for each layer
        self.n_layers = [None, None, None, None]
        self.k_layers = [None, None, None, None]

    def _connect_buttons(self):
        """Connect UI buttons to their respective methods."""

        # 1) Direct connections
        direct_map = {
            self.pushButton_Connect: self.Connect,
            self.pushButton_Disconnect: self.Disconnect,
            self.pushButton_Stop: self.Stop_Acquisition_Click,
            self.pushButton_Simulate: self.Simulate,
            self.pushButton_Wav_Range: self.pushButton_Wav_Range_Click,
            self.pushButton_Undo: self.pushButton_Undo_Click,
            self.pushButton_Fit: self.start_fitting,
            self.pushButton_Save_Reflected: self.Save_Reflected,
            self.pushButton_Save_Reference: self.Save_Reference,
            self.pushButton_Open_Data: self.openButton_Open_Data_Acquired_Clicked,
            self.pushButton_Open_Reference: self.openButton_Open_Reference_Clicked,
            self.pushButton_Open_Reflectance: self.openButton_Open_Reflectance_Clicked,
            self.pushButton_Clear_Messages: self.pushButton_Clear_Messages_Click,
        }

        for widget, func in direct_map.items():
            widget.clicked.connect(func)

        # 2) Acquisition buttons with parameterized lambda
        acquisition_map = {
            self.pushButton_Get_Reference: "reference",
            self.pushButton_Acquire: "data",
            self.pushButton_Live: "live",
        }

        for widget, mode in acquisition_map.items():
            widget.clicked.connect(lambda _, m=mode: self.acquire_data(m))

        # 3) Thickness modification (+ / -)
        self.pushButton_plus.clicked.connect(
            lambda: self._modify_layer_thickness(increase=True)
        )
        self.pushButton_minus.clicked.connect(
            lambda: self._modify_layer_thickness(increase=False)
        )

        # 4) Radio buttons (step selection)
        step_map = {
            self.radioButton_1: 1,
            self.radioButton_5: 5,
            self.radioButton_10: 10,
            self.radioButton_25: 25,
        }

        for widget, step in step_map.items():
            widget.clicked.connect(lambda _, s=step: self.set_step_thickness(s))

    def _connect_comboboxes(self):
        """Connect comboboxes to their respective methods."""

        # Selecting the number of layers
        self.comboBox_N_Layer.currentTextChanged.connect(
            self.on_combobox_changed_N_Layer
        )
        self.comboBox_Modify_What_Layer.currentTextChanged.connect(
            self.on_combobox_changed_Modify_What_Layer
        )

        # Selecting the material of substrate, 1st, 2nd and 3rd layer.
        layers = [
            (self.comboBox_Reference_Layer, -1),
            (self.comboBox_Substrate_Layer, 0),
            (self.comboBox_1st_Layer, 1),
            (self.comboBox_2nd_Layer, 2),
            (self.comboBox_3rd_Layer, 3),
            (self.comboBox_4th_Layer, 4),
        ]
        for combobox, number in layers:
            combobox.currentTextChanged.connect(
                lambda value, number=number: self.on_combobox_changed_Layer(
                    value, number
                )
            )

    # ----------------------------------------------------------------------------------
    # 2. UI SETUP (PLOTS, VISIBILITY, ETC.)
    # ----------------------------------------------------------------------------------
    def format_plot_0(self):
        """TOP graph"""
        self.pointer_spec_0 = self.graphicsView_Experimental_Data.addPlot()
        self.curve_data_exp = (
            self.pointer_spec_0.plot()
        )  # Reference to data_acquired curve
        self.curve_ref_exp = (
            self.pointer_spec_0.plot()
        )  # Reference to data_reference curve

        # Formatting the plot
        self.pointer_spec_0.setClipToView(True)
        self.pointer_spec_0.getAxis("left").setWidth(int(40))
        self.pointer_spec_0.getAxis("bottom").setHeight(int(40))
        self.pointer_spec_0.getAxis("left").setStyle(tickTextOffset=0)
        self.pointer_spec_0.showGrid(x=True, y=True)

        styles = {"color": "b", "font-size": "18px"}

        self.pointer_spec_0.setLabel("left", "Intensity (a.u.)", **styles)
        self.pointer_spec_0.setLabel("bottom", "Wavelength (nm)", **styles)

    def format_plot(self):
        """BOTTOM graph"""
        self.pointer_spec = self.graphicsView_Fitting_Data.addPlot()
        self.curve_exp = (
            self.pointer_spec.plot()
        )  # Creating a reference to the plotted curve
        self.curve_sim = (
            self.pointer_spec.plot()
        )  # Creating a reference to the plotted curve

        # Formatting the plot
        self.pointer_spec.setClipToView(True)
        self.pointer_spec.getAxis("left").setWidth(int(40))
        self.pointer_spec.getAxis("bottom").setHeight(int(40))
        self.pointer_spec.getAxis("left").setStyle(tickTextOffset=0)
        self.pointer_spec.showGrid(x=True, y=True)
        styles = {"color": "b", "font-size": "18px"}
        self.pointer_spec.setLabel("left", "Reflectance", **styles)
        self.pointer_spec.setLabel("bottom", "Wavelength (nm)", **styles)

        # Connect the mousePressEvent of the pointer_spec (PlotWidget) to the on_plot_clicked function
        self.pointer_spec.scene().sigMouseClicked.connect(self.on_plot_clicked)

    def _hide_all_layers(self, val):
        """Hide or show all optional layers based on val."""
        layers = [
            (
                self.label_2nd_Layer,
                self.comboBox_2nd_Layer,
                self.lineEdit_2nd_Layer_Thickness,
                self.label_2nd_Layer_nm,
                self.checkBox_Guess_2nd_Layer,
            ),
            (
                self.label_3rd_Layer,
                self.comboBox_3rd_Layer,
                self.lineEdit_3rd_Layer_Thickness,
                self.label_3rd_Layer_nm,
                self.checkBox_Guess_3rd_Layer,
            ),
            (
                self.label_4th_Layer,
                self.comboBox_4th_Layer,
                self.lineEdit_4th_Layer_Thickness,
                self.label_4th_Layer_nm,
                self.checkBox_Guess_4th_Layer,
            ),
        ]
        for layer in layers:
            self._set_layer_visibility(*layer, val)

    def _set_layer_visibility(self, label, combobox, lineedit, label_nm, checkbox, val):
        """Hide or show a specific layer's widgets based on val."""
        if val:
            label.hide()
            combobox.hide()
            lineedit.hide()
            label_nm.hide()
            checkbox.setEnabled(False)
        else:
            label.show()
            combobox.show()
            lineedit.show()
            label_nm.show()
            checkbox.setEnabled(True)

    def hide_labels_open(self, val):
        """Hide or show 'Loaded from file' labels based on val."""
        if val:
            self.label_Reference_Loaded.hide()
            self.label_Flake_Loaded.hide()
        else:
            self.label_Reference_Loaded.show()
            self.label_Flake_Loaded.show()

    def enable_measure_buttons(self, val):
        """Enable or disable measurement-related buttons based on val."""
        widgets = [
            self.pushButton_Disconnect,
            self.lineEdit_Integration_Time,
            self.lineEdit_Min_Wavelength,
            self.lineEdit_Max_Wavelength,
            self.pushButton_Get_Reference,
            self.pushButton_Acquire,
            self.pushButton_Live,
            self.pushButton_Stop,
            self.checkBox_Correct,
        ]
        for w in widgets:
            w.setEnabled(val)

    def pushButton_Clear_Messages_Click(self):
        """Clears the text browser messages."""
        self.textBrowser_Messages.clear()

    def _modify_layer_thickness(self, increase=True):
        """Increase or decrease the thickness of the selected layer by step_thickness."""
        lineedit = self._get_layer_lineedit(self.Modify_Layer_Number)
        if lineedit is None:
            return
        val = int(lineedit.text())
        val = val + self.step_thickness if increase else val - self.step_thickness
        if val < 0:
            val = 0
        lineedit.setText(str(val))
        self.get_lambdas()
        self.Simulate()

    def _validate_modify_layer(self, value):
        """Validate if the selected layer for modification is allowed based on the number of layers."""
        if self.Number_Layer < self.Modify_Layer_Number:
            self.error("Error", f"Only Selected {self.Number_Layer} Layer(s)!")
            self.comboBox_Modify_What_Layer.setCurrentIndex(self.Number_Layer - 1)
            return False
        return True

    def on_combobox_changed_Modify_What_Layer(self, value):
        """Handle the selection of which layer to modify thickness for."""
        mapping = {"1st layer": 1, "2nd layer": 2, "3rd layer": 3, "4th layer": 4}
        self.Modify_Layer_Number = mapping.get(value, 1)
        self._validate_modify_layer(value)

    def on_combobox_changed_N_Layer(self, value):
        """Handle the selection of the number of layers."""
        self.Number_Layer = int(value)
        layers_visibility = {
            1: [True, True, True],
            2: [False, True, True],
            3: [False, False, True],
            4: [False, False, False],
        }
        visibility = layers_visibility.get(self.Number_Layer, [True, True, True])
        self._set_layer_visibility(
            self.label_2nd_Layer,
            self.comboBox_2nd_Layer,
            self.lineEdit_2nd_Layer_Thickness,
            self.label_2nd_Layer_nm,
            self.checkBox_Guess_2nd_Layer,
            visibility[0],
        )
        self._set_layer_visibility(
            self.label_3rd_Layer,
            self.comboBox_3rd_Layer,
            self.lineEdit_3rd_Layer_Thickness,
            self.label_3rd_Layer_nm,
            self.checkBox_Guess_3rd_Layer,
            visibility[1],
        )
        self._set_layer_visibility(
            self.label_4th_Layer,
            self.comboBox_4th_Layer,
            self.lineEdit_4th_Layer_Thickness,
            self.label_4th_Layer_nm,
            self.checkBox_Guess_4th_Layer,
            visibility[2],
        )

        # Reset disabled layers (thickness + combobox)
        for layer_number, hide in enumerate(visibility, start=2):
            if hide:
                # Reset thickness to 0
                lineedit = self._get_layer_lineedit(layer_number)
                if lineedit:
                    lineedit.setText("0")

                # Reset combobox to "Select One"
                combobox = self._get_layer_combobox(layer_number)
                if combobox:
                    index = combobox.findText("Select One")
                    if index != -1:
                        combobox.setCurrentIndex(index)

    def on_combobox_changed_Layer(self, value, number):
        """Handle material selection for reference, substrate, or layer."""

        if value == "Select One":
            return

        # Path to n,k data
        pathtofolder = "refractive_index/"

        # Case 1: Reference material selected (number = -1)
        if number == -1:
            self._handle_reference_material(value)
            return

        # Case 2: Normal layer or substrate selected
        filepath = os.path.join(pathtofolder, f"{value}.txt")
        if not os.path.exists(filepath):
            self.error("File Error", f"Cannot find refractive index file:\n{filepath}")
            return

        try:
            data = np.loadtxt(filepath)
            lambdas_dat = data[1:, 0] * 1000  # to nm
            n_real = data[1:, 1]
            n_imag = data[1:, 2]

        except Exception as e:
            self.error("File Error", f"Error loading refractive index file:\n{e}")
            return

        # Build the cubic splines
        n_spline = CubicSpline(lambdas_dat, n_real)
        k_spline = CubicSpline(lambdas_dat, n_imag)

        # Assign based on target layer index
        layer_map = {
            0: ("n_Substrate", "k_Substrate"),
            1: ("n_1st_Layer", "k_1st_Layer"),
            2: ("n_2nd_Layer", "k_2nd_Layer"),
            3: ("n_3rd_Layer", "k_3rd_Layer"),
            4: ("n_4th_Layer", "k_4th_Layer"),
        }

        if number not in layer_map:
            self.error("Internal Error", f"Invalid layer number: {number}")
            return

        # Assign material to layer model
        n_attr, k_attr = layer_map[number]
        setattr(self, n_attr, n_spline)
        setattr(self, k_attr, k_spline)

        # IMPORTANT: Update list used by fitting model
        if number >= 1 and number <= 4:
            self.n_layers[number - 1] = n_spline
            self.k_layers[number - 1] = k_spline

    def _handle_reference_material(self, value):
        """Handle special rules when selecting a reference material."""

        if value == "Film_on_Substrate":
            # SAFETY CHECK: Must have >= 2 layers defined
            if self.Number_Layer < 2:
                self.error(
                    "Invalid Reference",
                    "A Film-on-Substrate reference requires at least TWO layers:\n"
                    "a substrate + one film.",
                )
                # Reset reference combobox to "Select One"
                idx = self.comboBox_Reference_Layer.findText("Select One")
                if idx >= 0:
                    self.comboBox_Reference_Layer.setCurrentIndex(idx)
                return

            # Substrate is whatever the user already selected
            substrate_text = self.comboBox_Substrate_Layer.currentText()

            if substrate_text == "Select One":
                self.error(
                    "Missing Substrate",
                    "To use a Film-on-Substrate reference, first choose the substrate material.",
                )
                return

            # Topmost film is the last active layer
            top_layer_index = self.Number_Layer  # layer numbering: 1-based
            top_layer_combo = {
                1: self.comboBox_1st_Layer,
                2: self.comboBox_2nd_Layer,
                3: self.comboBox_3rd_Layer,
                4: self.comboBox_4th_Layer,
            }.get(top_layer_index, None)

            top_layer_text = top_layer_combo.currentText() if top_layer_combo else None

            if top_layer_text in (None, "Select One"):
                self.error(
                    "Missing Layer",
                    "The top layer of the Film-on-Substrate reference is not selected.",
                )
                return

            # Inform the user what the reference physically is
            self.error(
                "Film-on-Substrate Reference Selected",
                f"The reference will be interpreted as:\n\n"
                f"  Substrate: {substrate_text}\n"
                f"  Top film: {top_layer_text}\n\n"
                f"Make sure you measured the reference on this film/substrate stack.",
            )

            return

        idx = self.comboBox_Substrate_Layer.findText(value)
        if idx >= 0:
            self.comboBox_Substrate_Layer.setCurrentIndex(idx)

    def _get_layer_lineedit(self, number):
        """Retrieve the line edit corresponding to a specific layer number."""
        return {
            1: self.lineEdit_1st_Layer_Thickness,
            2: self.lineEdit_2nd_Layer_Thickness,
            3: self.lineEdit_3rd_Layer_Thickness,
            4: self.lineEdit_4th_Layer_Thickness,
        }.get(number, None)

    def _get_layer_combobox(self, layer_number):
        """Retrieve the combobox corresponding to a specific layer number."""
        mapping = {
            1: self.comboBox_1st_Layer,
            2: self.comboBox_2nd_Layer,
            3: self.comboBox_3rd_Layer,
            4: self.comboBox_4th_Layer,
        }
        return mapping.get(layer_number, None)

    # Radio button selection
    def set_step_thickness(self, value):
        self.step_thickness = value

    def radioButton_1_selected(self):
        self.set_step_thickness(1)

    def radioButton_5_selected(self):
        self.set_step_thickness(5)

    def radioButton_10_selected(self):
        self.set_step_thickness(10)

    def radioButton_25_selected(self):
        self.set_step_thickness(25)

    # ----------------------------------------------------------------------------------
    # 3. ACQUISITION CONTROL
    # ----------------------------------------------------------------------------------
    def Connect(self):
        """Connect to the spectrometer device."""

        if not self.spectrometer_available:
            self.error(
                "Spectrometer Driver Missing",
                "The Thorlabs CCS200 driver is not installed or could not be loaded.\n"
                "Please check your installation.",
            )
            return
        self.flags["reference"] = False
        self.flags["reflected"] = False
        self.hide_labels_open(True)

        try:
            self.spectrometer.connect()
            self.enable_measure_buttons(True)
            self.pushButton_Connect.setEnabled(False)
            self.plot_Messages("blue", "Device Connected!")

        except RuntimeError as e:
            self.error("Error", str(e))

    def Disconnect(self):
        """Disconnect from the spectrometer device."""
        self.spectrometer.disconnect()
        self.enable_measure_buttons(False)
        self.pushButton_Connect.setEnabled(True)
        self.plot_Messages("blue", "Device Disconnected!")

    def acquire_data(self, type_data):
        """Launch spectrometer acquisition safely using WorkerThread_Acquire."""

        # If wavelength interval is locked, acquisition is not allowed
        if self.flags["interval"]:
            self.error("Error", "You must UNDO the wavelength selection first!")
            return

        # Reset state
        self.flags["undo"] = False
        self.flags["plot"] = False

        # Prevent double-starting the worker
        if hasattr(self, "worker_acquisition") and self.worker_acquisition.isRunning():
            self.error("Error", "Acquisition already running!")
            return

        # Disable measurement UI but keep STOP button active
        self.enable_measure_buttons(False)
        self.pushButton_Stop.setEnabled(True)

        # Timer to update progress bar
        self._init_progress_timer()

        text_integration_time = self.lineEdit_Integration_Time.text()
        self.integration_time = float(text_integration_time)

        # Create worker thread
        self.worker_acquisition = WorkerThread_Acquire(
            self.spectrometer,
            self.lineEdit_Min_Wavelength,
            self.lineEdit_Max_Wavelength,
            self.integration_time,
            type_data,
        )

        # Thread → GUI connections
        self.worker_acquisition.emit_spectrum.connect(
            self.prepare_data
        )  # Process acquired data
        self.worker_acquisition.start_timer_progress.connect(
            self.set_progressBar
        )  # Start progress bar
        self.worker_acquisition.sig_message_error.connect(self.error)  # Error messages
        self.worker_acquisition.finished.connect(self.on_finished_acquisition)

        # GUI → Thread (stop signal)
        self.sig_stop_acquisition.connect(self.worker_acquisition.stop)

        # Start background acquisition
        self.worker_acquisition.start()

        # Inform user
        self.plot_Messages("green", f"Acquiring {type_data} spectrum...")

    def Stop_Acquisition_Click(self):
        """User pressed STOP button."""
        if hasattr(self, "worker_acquisition"):
            self.sig_stop_acquisition.emit()  # Ask thread to stop
        self.plot_Messages("green", "Acquisition Stopped!")

    def on_finished_acquisition(self):
        """Executed when the worker ends normally or after STOP."""
        self.enable_measure_buttons(True)
        self.timer.stop()
        self.progressBar.setValue(0)

    # ----------------------------------------------------------------------------------
    # 4. ACQUISITION HELPER LOGIC
    # ----------------------------------------------------------------------------------
    def _init_progress_timer(self):
        """Configure progress bar timer."""
        self.value = 0
        self.progressBar.setValue(0)

        # Compute the update interval (100 steps per acquisition)
        integration_ms = float(self.lineEdit_Integration_Time.text()) * 1000
        update_interval = max(
            10, int(integration_ms / 100)
        )  # Prevent zero or tiny values

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_progress)
        self.timer.setInterval(update_interval)

    def set_progressBar(self, val_bar):
        """Worker requests progress-bar start."""
        if val_bar == 1:
            self.timer.start()

    def update_progress(self):
        """Update progress bar every timer tick."""
        self.value += 1
        if self.value <= 100:
            self.progressBar.setValue(self.value)
        else:
            self.timer.stop()

    def prepare_data(self, wavelengths, scandata, type_data):
        """Prepare and process spectral data based on provided wavelengths and scan data.

        Args:
            wavelengths (list or array-like): The wavelengths to be processed.
            scandata (array-like): The scan data corresponding to the provided wavelengths.
            type_data (str): The type of data being processed. Can be "data", "live", or "reference".

        Returns:
            None: The function modifies the object's attributes and may plot data but does not return a value.

        Raises:
            ValueError: If the reference data is missing when correction is enabled.

        Notes:
            - The function checks if the wavelengths are within a defined subset and processes the scan data accordingly.
            - If the type_data is "data" or "live", it checks if correction is enabled and applies it if necessary.
            - If the type_data is "reference", it stores the reference data for future corrections.
            - The function also updates flags and plots the acquired data.
        """

        # ALWAYS update lambdas when acquiring from the spectrometer
        self.lambdas = np.array(wavelengths, dtype=float)

        # 1) Subset wavelengths according to GUI interval
        # (old code ALWAYS cropped during acquisition)
        self.get_lambdas()
        if not self.define_subset_lambdas(self.lambdas, scandata):
            return

        # After cropping:
        wl = self.subset_wavelengths
        data = self.subset_scandata

        # HANDLE ACQUIRED DATA ("data" or "live")
        if type_data in ("data", "live"):
            correction_enabled = self.checkBox_Correct.isChecked()

            if correction_enabled:
                # Reference required for correction
                if not self.flags["reference"]:
                    self.error(
                        "Missing Data", "You must get the Reference background first!"
                    )
                    if hasattr(self, "worker_acquisition"):
                        self.worker_acquisition.stop()
                    return

                # Corrected reflectance = I_flake / I_reference
                self.data_acquired = data / self.data_reference
                self.int_on_flake = data

                self.plot_Messages("green", "Info:")
                self.plot_Messages("green", "Corrected to reference.")

            else:
                # No correction
                self.data_acquired = data.copy()
                self.int_on_flake = data

                self.plot_Messages("green", "Info:")
                self.plot_Messages("green", "Uncorrected spectrum acquired.")

            # Flags
            self.flags["reflected"] = True
            self.flags["plot"] = True

            # PLOT DATA (top graph)
            pen = pg.mkPen(color="r", width=2)
            self.curve_data_exp.setData(wl, self.data_acquired, pen=pen)

        # HANDLE REFERENCE DATA ("reference")
        elif type_data == "reference":
            self.data_reference = data.copy()
            self.flags["reference"] = True
            self.flags["plot"] = True

            self.plot_Messages("green", "Info:")
            self.plot_Messages("green", "Reference Data acquired!")

            # PLOT REFERENCE (top graph)
            pen = pg.mkPen(color="b", width=2)
            self.curve_ref_exp.setData(wl, self.data_reference, pen=pen)

        # UNKNOWN TYPE → ignore
        else:
            return

    # ----------------------------------------------------------------------------------
    # 5. FILE I/O (OPEN / SAVE)
    # ----------------------------------------------------------------------------------
    def _open_spectrum_file(self, title="Open Spectrum File"):
        """Open a spectrum file safely and return (wavelengths, intensities) or None."""

        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, title, "", "Text Files (*.txt);;All Files (*)", options=options
        )

        if not file_path:
            return None  # User cancelled

        try:
            data = np.loadtxt(file_path)
            if data.shape[1] < 2:
                raise ValueError(
                    "File must contain at least two columns (λ, intensity)."
                )
            wavelengths = data[:, 0]
            intensities = data[:, 1]
            return wavelengths, intensities

        except Exception as e:
            self.error("File Error", f"Cannot load file:\n{file_path}\n\n{e}")
            return None

    def _update_wavelength_boxes(self, wavelengths):
        """Update GUI wavelength range boxes based on loaded data."""
        self.lineEdit_Min_Wavelength.setText(str(wavelengths[0]))
        self.lineEdit_Max_Wavelength.setText(str(wavelengths[-1]))
        self.get_lambdas()

    def openButton_Open_Data_Acquired_Clicked(self):
        """Load reflected (flake) spectrum from file."""

        self.flags["undo"] = False
        self.flags["reflected_open"] = True

        result = self._open_spectrum_file("Open Reflected Spectrum")
        if result is None:
            return

        wavelengths, intensities = result
        self.lambdas = wavelengths
        self.data_acquired = intensities
        self.flags["reflected"] = True

        # Update GUI wavelength boxes
        self._update_wavelength_boxes(self.lambdas)

        # Plot data (upper panel)
        pen = pg.mkPen(color="b", width=2)
        self.curve_data_exp.setData(self.lambdas, self.data_acquired, pen=pen)

        # UI feedback
        if hasattr(self, "label_Flake_Loaded"):
            self.label_Flake_Loaded.show()

        self.plot_Messages("green", "Flake spectrum loaded successfully.")

    def openButton_Open_Reference_Clicked(self):
        """Load reference (substrate) spectrum from file."""

        self.flags["undo"] = False

        result = self._open_spectrum_file("Open Reference Spectrum")
        if result is None:
            return

        wavelengths, intensities = result
        self.lambdas = wavelengths
        self.data_reference = intensities
        self.flags["reference_open"] = True
        self.flags["reference"] = True

        # Update wavelength boxes
        self._update_wavelength_boxes(self.lambdas)

        # Clear previous reference curve
        if hasattr(self.curve_ref_exp, "clear"):
            self.curve_ref_exp.clear()

        # Plot reference spectrum
        pen = pg.mkPen(color="r", width=2)
        self.curve_ref_exp.setData(self.lambdas, self.data_reference, pen=pen)

        # UI feedback
        if hasattr(self, "label_Reference_Loaded"):
            self.label_Reference_Loaded.show()

        self.plot_Messages("green", "Reference spectrum loaded successfully.")

    def openButton_Open_Reflectance_Clicked(self):
        """Load reflectance spectrum from file (already processed)."""

        self.flags["undo"] = False

        result = self._open_spectrum_file("Open Reflectance Spectrum")
        if result is None:
            return

        wavelengths, intensities = result

        self.lambdas = wavelengths
        self.exp_reflectance_corr = intensities  # ESTA es la reflectancia experimental

        self.flags["reflectance"] = True
        self.flags["reference"] = False
        self.flags["reflected"] = False

        self._update_wavelength_boxes(self.lambdas)

        pen = pg.mkPen(color="g", width=2)
        self.curve_exp.setData(self.lambdas, self.exp_reflectance_corr, pen=pen)

        if hasattr(self, "label_Reflectance_Loaded"):
            self.label_Reflectance_Loaded.show()

        self.plot_Messages("green", "Reflectance spectrum loaded successfully.")

    def _save_spectrum(self, wavelengths, spectrum, success_message):
        """Generic method to save wavelength–spectrum data to a TXT file."""

        if wavelengths is None or spectrum is None:
            self.error("Error", "No data available to save.")
            return

        # Combine wavelength + data
        combined = np.column_stack((wavelengths, spectrum))

        # Ask folder
        folder = filedialog.askdirectory(title="Select Folder")
        if not folder:  # user canceled
            self.plot_Messages("blue", "Save canceled by user.")
            return

        # Ask filename
        file_path = filedialog.asksaveasfilename(
            initialdir=folder,
            title="Save As",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
        )

        if not file_path:  # user canceled
            self.plot_Messages("blue", "Save canceled by user.")
            return

        # Save data
        try:
            np.savetxt(file_path, combined, fmt="%.8f", delimiter="\t")
            self.plot_Messages("green", "Info:")
            self.plot_Messages("green", success_message)
        except Exception as e:
            self.error("Error", f"Could not save file:\n{e}")

    def Save_Reflected(self):
        """Saves the reflected spectrum data if available."""
        if not self.flags["plot"]:
            self.error("Error", "No reflected data to save!")
            return

        self._save_spectrum(
            wavelengths=self.lambdas,
            spectrum=self.subset_scandata,
            success_message="Reflected spectrum saved successfully!",
        )

    def Save_Reference(self):
        """Saves the reference spectrum data if available."""
        if not self.flags["reference"]:
            self.error("Error", "No reference data to save!")
            return

        self._save_spectrum(
            wavelengths=self.lambdas,
            spectrum=self.data_reference,
            success_message="Reference spectrum saved successfully!",
        )

    # ----------------------------------------------------------------------------------
    # 6. WAVELENGTH SELECTION (ZOOM FOR FITTING)
    # ----------------------------------------------------------------------------------
    def pushButton_Wav_Range_Click(self):
        """Enable wavelength range selection on the plot."""
        self.pushButton_Wav_Range.setEnabled(False)
        self.flags["event_enabled"] = True
        self.cont_clicks = 0

        self.label_Select_Wav_Ini.setStyleSheet("color: red;")
        self.label_Select_Wav_Ini.setText("Select First Point")
        self.label_Select_Wav_End.setText("")

    def pushButton_Undo_Click(self):
        """Undo wavelength range selection and restore original data."""
        self.flags["undo"] = True
        self.flags["interval"] = False

        # Remove all vertical lines
        self._clear_vertical_lines()

        # Restore full spectrum
        self._restore_original_spectrum()

        # Update GUI wavelength fields
        self.get_lambdas()
        self.update_wav_fit()

        # Recalculate simulation
        self.Simulate()

        self.pushButton_Undo.setEnabled(False)

        self.plot_Messages("green", "Info:")
        self.plot_Messages("green", "Zoom undone!")

    def on_plot_clicked(self, event):
        if not self.flags["event_enabled"]:
            return

        pos = self.pointer_spec.vb.mapSceneToView(event.scenePos())
        x = round(pos.x(), 2)

        # Ignore clicks outside wavelength range
        if x < self.lambdas[0] or x > self.lambdas[-1]:
            return

        self.cont_clicks += 1

        # FIRST CLICK: store ini_lambda and draw first selection line
        if self.cont_clicks == 1:
            # Clear any previous selection ONLY NOW (not before knowing click number!)
            self._clear_vertical_lines()

            self.ini_lambda = x
            self._draw_selection_line(x)

            self.label_Select_Wav_Ini.setText("")
            self.label_Select_Wav_End.setStyleSheet("color: red;")
            self.label_Select_Wav_End.setText("Select Second Point")
            return

        # SECOND CLICK: store fin_lambda and crop spectrum
        elif self.cont_clicks == 2:
            self.fin_lambda = x
            self._draw_selection_line(x)

            self.label_Select_Wav_End.setText(
                ""
            )  # Remove the "Select Second Point" instruction

            self.flags["interval"] = True
            self.flags["event_enabled"] = False
            self.cont_clicks = 0

            # Save original arrays
            self._save_original_spectrum()

            # Crop
            self._crop_spectrum(self.ini_lambda, self.fin_lambda)

            self.pushButton_Undo.setEnabled(True)
            self.pushButton_Wav_Range.setEnabled(True)

            # Update UI
            self.update_wav_fit()

            # Refresh simulation
            self.Simulate()

            self.plot_Messages("green", "Info:")
            self.plot_Messages("green", "Range of wavelengths selected (Zoom)!")

    def _clear_vertical_lines(self):
        """Remove all vertical selection lines from the plot."""
        for line in self.vertical_lines:
            self.pointer_spec.removeItem(line)
        self.vertical_lines.clear()

    def _draw_selection_line(self, x):
        """Draw a vertical dashed red line at x."""
        line = QGraphicsLineItem(
            x,
            self.pointer_spec.viewRect().bottom(),
            x,
            self.pointer_spec.viewRect().top(),
        )
        pen = QPen(QColor(Qt.red))
        pen.setStyle(Qt.DotLine)
        line.setPen(pen)
        self.pointer_spec.addItem(line)
        self.vertical_lines.append(line)
        return line

    def _crop_spectrum(self, start, end):
        """Crop all wavelength-dependent arrays between start and end."""
        idx1 = np.searchsorted(self.lambdas, start, side="left")
        idx2 = np.searchsorted(self.lambdas, end, side="right")

        self.lambdas = self.lambdas[idx1:idx2]
        self.data_reference = self.data_reference[idx1:idx2]
        self.data_acquired = self.data_acquired[idx1:idx2]
        self.exp_reflectance_corr = self.exp_reflectance_corr[idx1:idx2]

        # Update GUI
        self.label_Wav_Ini.setText(str(self.lambdas[0]))
        self.label_Wav_End.setText(str(self.lambdas[-1]))

    def _save_original_spectrum(self):
        """Store original arrays before cropping."""
        self.lambdas_old = self.lambdas.copy()
        self.data_reference_old = self.data_reference.copy()
        self.data_acquired_old = self.data_acquired.copy()
        self.exp_reflectance_corr_old = self.exp_reflectance_corr.copy()

    def _restore_original_spectrum(self):
        """Restore original arrays after undo."""
        self.lambdas = self.lambdas_old
        self.data_reference = self.data_reference_old
        self.data_acquired = self.data_acquired_old
        self.exp_reflectance_corr = self.exp_reflectance_corr_old

    def update_wav_fit(self):
        """Update the displayed wavelength range for fitting."""
        self.label_Wav_Ini.setText(str(self.ini_lambda))
        self.label_Wav_End.setText(str(self.fin_lambda))

    # ----------------------------------------------------------------------------------
    # 7. SIMULATION LOGIC
    # ----------------------------------------------------------------------------------
    def Simulate(self):
        """
        Perform the full optical simulation using ThinFilmStack.

        This includes:
        - Validating that required spectra exist
        - Correcting experimental reflectance against the reference
        - Normalizing if requested
        - Loading n(λ), k(λ) for each selected layer
        - Building the thin-film stack (layers + substrate)
        - Computing theoretical reflectance
        - Plotting both experimental and simulated curves
        """
        # Check if reflectance was directly loaded
        direct_reflectance = self.flags.get("reflectance", False)

        # 1) VALIDATE REQUIRED INPUT DATA
        # Need reflected data OR direct reflectance
        if not (
            self.flags["reflected"]
            or self.flags["reflected_open"]
            or direct_reflectance
        ):
            return self.error(
                "Missing Data",
                "You must load or acquire a reflected spectrum or a reflectance spectrum.",
            )

        # Reference only required if we are NOT using direct reflectance
        if not direct_reflectance:
            if not (self.flags["reference"] or self.flags["reference_open"]):
                return self.error(
                    "Missing Data", "You must load or acquire a reference spectrum."
                )
        self.get_lambdas()

        # The user must select which material corresponds to the reference substrate.
        ref_material = self.comboBox_Reference_Layer.currentText()
        if ref_material == "Select One":
            return self.error("Missing Data", "Select Reference Material.")

        if not direct_reflectance:
            # 2) COMPUTE EXPERIMENTAL REFLECTANCE R_exp(λ)
            # Store raw flake signal as intensity on flake.
            self.int_on_flake = self.data_acquired

            # Compute reference-corrected experimental reflectance.
            # (This computes: R_exp = I_flake / I_source, where I_source is
            # estimated from the reference spectrum.)
            self.acquired_data_correction(ref_material)

        else:
            # Reflectance already provided
            self.plot_Messages("green", "Using directly loaded reflectance spectrum.")

        # Smoothing of experimental reflectance before fitting (if requested)
        mode = self.get_smoothing_mode()
        if mode == "savgol":
            self.exp_reflectance_corr = medfilt(
                self.exp_reflectance_corr, kernel_size=5
            )
            self.exp_reflectance_corr = self.smooth_savgol(
                self.exp_reflectance_corr, window=51, poly=2
            )

        # Optional normalization of experimental reflectance.
        if self.checkBox_normalize.isChecked():
            self.exp_reflectance_corr = self.exp_reflectance_corr - np.min(
                self.exp_reflectance_corr
            )
            self.exp_reflectance_corr = self.exp_reflectance_corr / np.max(
                self.exp_reflectance_corr
            )

        # 3) READ THICKNESSES FOR ALL LAYERS
        d1 = float(self.lineEdit_1st_Layer_Thickness.text())
        d2 = float(self.lineEdit_2nd_Layer_Thickness.text())
        d3 = float(self.lineEdit_3rd_Layer_Thickness.text())
        d4 = float(self.lineEdit_4th_Layer_Thickness.text())

        # 4) VALIDATE THAT ALL ACTIVE LAYERS HAVE MATERIAL ASSIGNED
        # Each selected layer must already have an n,k dispersion function loaded.
        for i in range(self.Number_Layer):
            if self.n_layers[i] is None or self.k_layers[i] is None:
                self.error("Missing Data", f"Select material for layer {i + 1}.")

        # 5) BUILD THE THIN FILM STACK (incident medium = air)
        stack = ThinFilmStack(incident_n=1.0, incident_k=0.0)  # Air entrance medium

        # Combine GUI widgets with their thicknesses
        layer_widgets = [
            (self.comboBox_1st_Layer, d1),
            (self.comboBox_2nd_Layer, d2),
            (self.comboBox_3rd_Layer, d3),
            (self.comboBox_4th_Layer, d4),
        ]

        # For each active layer: load n(λ), k(λ), add to optical stack.
        for i in range(self.Number_Layer):
            material = layer_widgets[i][0].currentText()
            thickness = layer_widgets[i][1]

            # Load dispersion curves from refractive_index/<material>.txt
            n_spline, k_spline = self._load_material_dispersion(material)

            # Add layer to simulation stack
            stack.add_layer(n_spline, k_spline, thickness)

        # 6) ADD SUBSTRATE LAYER (always present, zero thickness)
        substrate = self.comboBox_Substrate_Layer.currentText()
        n_sub, k_sub = self._load_material_dispersion(substrate)
        stack.add_layer(n_sub, k_sub, d=0.0)

        # 7) COMPUTE THEORETICAL REFLECTANCE USING ThinFilmStack
        sim_ref = stack.reflectance(
            wavelength=self.lambdas,
            NA=float(self.lineEdit_NA.text()) if hasattr(self, "lineEdit_NA") else 0.0,
            polarization="unpolarized",
        )

        # Optional normalization of simulated reflectance.
        if self.checkBox_normalize.isChecked():
            sim_ref = sim_ref - np.min(sim_ref)
            sim_ref = sim_ref / np.max(sim_ref)

        # 8) PLOT EXPERIMENTAL AND SIMULATED REFLECTANCE
        pen_exp = pg.mkPen(color="r", width=2)
        self.curve_exp.setData(self.lambdas, self.exp_reflectance_corr, pen=pen_exp)

        pen_sim = pg.mkPen(color="b", width=2)
        self.curve_sim.setData(self.lambdas, sim_ref, pen=pen_sim)

        self.plot_Messages("green", "Simulation Plotted!")

        # Enable fitting and wavelength selection now that simulation is available.
        self.pushButton_Fit.setEnabled(True)
        self.pushButton_Wav_Range.setEnabled(True)
        self.update_wav_fit()

    def acquired_data_correction(self, ref_material):
        """
        Compute experimental reflectance:
            R_exp(λ) = I_flake(λ) / I_source(λ)

        The light source intensity I_source(λ) is estimated from:
            I_reference = I_source * R_substrate
            → I_source = I_reference / R_substrate
        """

        # -------- Case 1: bare substrate --------
        if ref_material != "Film_on_Substrate":
            # Load n(λ), k(λ) of the reference substrate
            n_ref, k_ref = self._load_material_dispersion(ref_material)

            # Build a stack consisting ONLY of the reference substrate
            stack_ref = ThinFilmStack()
            stack_ref.add_layer(n_ref, k_ref, d=0)

            # Compute reflectance of substrate alone
            Rsub = stack_ref.reflectance(self.lambdas)

        if ref_material == "Film_on_Substrate":
            # Build a stack consisting of the substrate + a layer
            stack_ref = ThinFilmStack()

            # Layer next to substrate properties
            layer_number = self.Number_Layer
            print(layer_number)
            layer_combo = self._get_layer_combobox(layer_number)
            layer_edit = self._get_layer_lineedit(layer_number)
            material = layer_combo.currentText()
            print(material)
            thickness = float(layer_edit.text())
            print(thickness)
            # Load dispersion curves from refractive_index/<material>.txt
            n_spline, k_spline = self._load_material_dispersion(material)

            # Add layer to simulation stack
            stack_ref.add_layer(n_spline, k_spline, thickness)

            # Substrate properties
            substrate = self.comboBox_Substrate_Layer.currentText()
            n_sub, k_sub = self._load_material_dispersion(substrate)
            stack_ref.add_layer(n_sub, k_sub, d=0.0)

            # Compute reflectance of the multilayer
            Rsub = stack_ref.reflectance(self.lambdas)

        # Estimate incident light intensity I_source(λ)
        self.int_light_source = self.data_reference / Rsub

        # Compute experimental reflectance of the flake
        self.exp_reflectance_corr = self.int_on_flake / self.int_light_source

        # Optional amplitude normalization
        if self.checkBox_normalize.isChecked():
            R = self.exp_reflectance_corr
            self.exp_reflectance_corr = (R - R.min()) / (R.max() - R.min())

        self.plot_Messages("green", "Info:")
        self.plot_Messages("green", "Correction to Reference has been done!")

    def _load_material_dispersion(self, name):
        """Load n(λ), k(λ) from text file using CubicSpline."""
        path = f"refractive_index/{name}.txt"
        data = np.loadtxt(path)

        lambdas = data[1:, 0] * 1000.0  # nm
        n_real = data[1:, 1]
        n_imag = data[1:, 2]

        n = CubicSpline(lambdas, n_real)
        k = CubicSpline(lambdas, n_imag)
        return n, k

    def get_lambdas(self):
        """Retrieve initial and final wavelengths from GUI."""
        lambda0 = self.lineEdit_Min_Wavelength.text()
        self.ini_lambda = float(lambda0)
        lambda1 = self.lineEdit_Max_Wavelength.text()
        self.fin_lambda = float(lambda1)

    # -----------------------------------------------------------------------------------
    # 8. FITTING LOGIC
    # -----------------------------------------------------------------------------------
    def start_fitting(self):
        """
        Launch nonlinear fitting of the unknown layer thicknesses.
        This function prepares the data, builds the reflectance model,
        configures the worker thread, and executes the fit asynchronously.
        """

        self.pushButton_Fit.setEnabled(
            False
        )  # Prevent the user from launching multiple fits simultaneously.

        self.get_lambdas()  # Ensure wavelength bounds (ini_lambda, fin_lambda) reflect UI values.

        wl = self.lambdas.copy()  # Copy working wavelength array.

        # Smoothing of experimental reflectance before fitting (if requested)
        mode = self.get_smoothing_mode()
        if mode == "savgol":
            self.exp_reflectance_corr = medfilt(
                self.exp_reflectance_corr, kernel_size=5
            )
            self.exp_reflectance_corr = self.smooth_savgol(
                self.exp_reflectance_corr, window=51, poly=2
            )

        # 1) NORMALIZE EXPERIMENTAL REFLECTANCE (IF REQUESTED)
        if self.checkBox_normalize.isChecked():
            self.exp_reflectance_corr = (
                self.exp_reflectance_corr - self.exp_reflectance_corr.min()
            )
            self.exp_reflectance_corr = (
                self.exp_reflectance_corr / self.exp_reflectance_corr.max()
            )
        # y_exp is the target curve fitted by the reflectance model.
        y_exp = self.exp_reflectance_corr.copy()

        # 2) READ CURRENT THICKNESS VALUES FROM GUI
        d1 = float(self.lineEdit_1st_Layer_Thickness.text())
        d2 = float(self.lineEdit_2nd_Layer_Thickness.text())
        d3 = float(self.lineEdit_3rd_Layer_Thickness.text())
        d4 = float(self.lineEdit_4th_Layer_Thickness.text())
        d_layers = [d1, d2, d3, d4]  # List of nominal thicknesses.
        print("Current thicknesses:", d_layers)

        # 3) DETERMINE WHICH LAYERS SHOULD BE FITTED
        # unknown_layers stores the indices of layers whose thickness
        # is treated as an optimization variable.
        unknown_layers = []
        if self.checkBox_Guess_1st_Layer.isChecked():
            unknown_layers.append(0)
        if self.checkBox_Guess_2nd_Layer.isChecked():
            unknown_layers.append(1)
        if self.checkBox_Guess_3rd_Layer.isChecked():
            unknown_layers.append(2)
        if self.checkBox_Guess_4th_Layer.isChecked():
            unknown_layers.append(3)

        if len(unknown_layers) == 0:
            self.error("Error", "No layer is selected for fitting.")
            return

        print("Fitting layers:", unknown_layers)
        # 4) REFERENCE TO n(λ) AND k(λ) FOR EACH LAYER
        # These arrays contain CubicSpline objects assigned earlier in the GUI.
        n_funcs = self.n_layers
        k_funcs = self.k_layers
        print("n_funcs:", n_funcs)
        print("k_funcs:", k_funcs)

        # 5) DEFINE THE MODEL USED BY CURVE-FIT: R_sim(λ, params)
        def model_reflectance(wavelength, *params):
            """
            Build a thin-film stack with the updated thickness parameters
            and compute simulated reflectance at the given wavelengths.
            """

            # Clone original thickness values.
            d = d_layers.copy()

            # Replace unknown thicknesses with current fit parameters.
            for i, layer_idx in enumerate(unknown_layers):
                d[layer_idx] = params[i]

            # Build simulation stack.
            stack = ThinFilmStack(incident_n=1.0, incident_k=0.0)

            # Add active layers in the order selected in the GUI.
            N_active_layers = int(self.comboBox_N_Layer.currentText())
            for i in range(N_active_layers):
                stack.add_layer(
                    n_funcs[i],  # n(λ)
                    k_funcs[i],  # k(λ)
                    d[i],  # updated thickness
                )

            # Add substrate
            substrate = self.comboBox_Substrate_Layer.currentText()
            n_sub, k_sub = self._load_material_dispersion(substrate)
            stack.add_layer(n_sub, k_sub, 0.0)

            # Compute reflectance curve for given wavelengths.
            return stack.reflectance(
                wavelength,
                NA=self.Numerical_Aperture,
                normalize=self.checkBox_normalize.isChecked(),
            )

        # Initial guess: the current GUI thicknesses of the unknown layers.
        p0 = [d_layers[i] for i in unknown_layers]

        # Bounds: each fitted thickness must be >= 0, no upper bound.
        bounds = (np.zeros(len(p0)), np.full(len(p0), np.inf))

        # 6) PREPARE THREAD + WORKER FOR PARALLEL FITTING
        from PyQt5.QtCore import QThread
        from workers.fitting_worker import FittingWorker

        # Create thread container.
        self.thread = QThread()

        # Create worker that will run curve_fit() inside the thread.
        self.worker = FittingWorker(model_reflectance, wl, y_exp, p0, bounds)

        # Move worker logic into the new thread.
        self.worker.moveToThread(self.thread)

        # When thread starts, worker begins curve_fit() execution.
        self.thread.started.connect(self.worker.run)

        # When worker finishes, update GUI with results.
        self.worker.finished.connect(self.finish_fitting)

        # Report any computation error.
        self.worker.error.connect(lambda msg: self.error("Fitting failed", msg))

        # Proper cleanup when finished.
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

        # Start asynchronous fitting.
        self.thread.start()

    def finish_fitting(self, result):
        """
        Handle the results returned from the worker thread after fitting.
        Updates plots, GUI labels, and re-enables the Fit button.
        """

        # Extract optimized parameters and fitted reflectance curve.
        popt = result["popt"]  # Array of optimized thicknesses
        y_fit = result["y_fit"]  # Simulated reflectance using optimized values

        # Plot experimental reflectance (red)
        pen_exp = pg.mkPen(color="r", width=2)
        self.curve_exp.setData(self.lambdas, self.exp_reflectance_corr, pen=pen_exp)

        # Plot fitted reflectance (orange)
        pen_fit = pg.mkPen(color=(255, 165, 0), width=2)
        self.curve_sim.setData(self.lambdas, y_fit, pen=pen_fit)

        # Identify which layers were fitted
        unknown_layers = []
        if self.checkBox_Guess_1st_Layer.isChecked():
            unknown_layers.append(1)
        if self.checkBox_Guess_2nd_Layer.isChecked():
            unknown_layers.append(2)
        if self.checkBox_Guess_3rd_Layer.isChecked():
            unknown_layers.append(3)
        if self.checkBox_Guess_4th_Layer.isChecked():
            unknown_layers.append(4)

        # Build formatted text
        results_text = []
        for i, layer_number in enumerate(unknown_layers):
            t = popt[i]
            results_text.append(f"Layer {layer_number}: {t:.0f} nm")

        # Join results for GUI
        results_joined = " | ".join(results_text)

        # Display in the label (only 1st layer)
        self.label_Thickness_Estimation.setText(f"{popt[0]:.0f}")

        # Feedback in textBrowser
        self.plot_Messages("green", "Fitting done!")
        self.plot_Messages("green", f"Estimated thicknesses: {results_joined}")

        # Re-enable Fit button
        self.pushButton_Fit.setEnabled(True)

    def define_subset_lambdas(self, wavelengths, scandata):
        """
        Extract data within the wavelength fitting bounds (ini_lambda, fin_lambda).
        Updates:
            - self.subset_wavelengths
            - self.subset_scandata
            - self.exp_reflectance_corr (if applicable)
            - self.lambdas (used globally)
        Returns:
            True if valid, False if selection yields an empty interval.
        """

        # Build mask identifying wavelengths inside the selected interval.
        mask = (wavelengths >= self.ini_lambda) & (wavelengths <= self.fin_lambda)

        if not np.any(mask):
            self.error(
                "Range Error", "No wavelengths fall inside the selected interval."
            )
            return False

        # Subset wavelength and raw scan data.
        self.subset_wavelengths = wavelengths[mask]
        self.subset_scandata = scandata[mask]

        # If exp_reflectance_corr exists and matches array size,
        # subset it consistently.
        if (
            hasattr(self, "exp_reflectance_corr")
            and isinstance(self.exp_reflectance_corr, np.ndarray)
            and len(self.exp_reflectance_corr) == len(wavelengths)
        ):
            self.subset_exp_reflectance = self.exp_reflectance_corr[mask]
            self.exp_reflectance_corr = self.subset_exp_reflectance

        # Update global wavelength array for simulation & fitting.
        self.lambdas = self.subset_wavelengths

        return True

    # -----------------------------------------------------------------------------------
    # 9. Plotting & Messages
    # -----------------------------------------------------------------------------------
    def plot_Messages(self, colortext, printText):
        """Function to print messages in the text browser with color formatting."""
        text5 = printText
        text1 = "<font color='"
        text2 = colortext
        text3 = "' size='3'><"
        text4 = ">"
        text6 = "\n</font>"
        textToJoin = [text1, text2, text3, text2, text4, text5, text6]
        textToPrint = "".join(textToJoin)

        self.textBrowser_Messages.append(textToPrint)

    def plot_exp_data(self, color_, graph, type_data):
        """Plot experimental data on the specified graph."""
        pen = pg.mkPen(color=color_, width=2)

        if graph == "top" and type_data == "data":
            if self.flags["plot_ref"]:
                self.curve_ref_exp.clear()
                self.curve_data_exp.setData(
                    self.subset_wavelengths, self.data_acquired, pen=pen, label="Data"
                )
        if graph == "top" and type_data == "reference":
            self.curve_ref_exp.clear()
            self.curve_data_exp.clear()
            self.curve_ref_exp.setData(
                self.subset_wavelengths, self.data_reference, pen=pen, label="Reference"
            )

    # -----------------------------------------------------------------------------------
    # 10. GENERAL AUXILIARY FUNCTIONS
    # -----------------------------------------------------------------------------------

    def error(self, title, msg):
        QtWidgets.QMessageBox.warning(self, title, msg, QtWidgets.QMessageBox.Ok)

    def smooth_savgol(self, y, window=15, poly=3):
        window = max(5, int(window) | 1)  # enforce odd window
        return savgol_filter(y, window_length=window, polyorder=poly)

    def get_smoothing_mode(self):
        """
        Returns 'none' or 'savgol' depending on comboBox selection.
        """
        mode = self.comboBox_smoothing.currentText()

        if mode.lower().startswith("savit"):  # Savitzky–Golay
            return "savgol"

        return "none"
