# Ref_NA/hardware/spectrometer_controller.py

"""
SpectrometerController

Notes on Thorlabs CCS Device Identification:
-------------------------------------------------------------

To connect a CCS spectrometer via the Thorlabs .NET interop library,
you must construct a VISA-style resource name. The instrument model
is encoded in its hexadecimal ID:

    0x8081 → CCS100
    0x8083 → CCS125
    0x8085 → CCS150
    0x8087 → CCS175
    0x8089 → CCS200

Example resource string format:

    instrumentNumber = "0x8089"       # CCS200
    resourceName = "USB0::0x1313::" + instrumentNumber +
                   "::M" + SERIAL_NUMBER + "::RAW"

The serial number can be read using the Thorlabs sample application.
"""

import sys
import numpy as np

# pythonnet (.NET CLR integration)
import pythonnet  # Required for connection with CCS200 spectrometer
import clr
from System import Int16, Double, Array, Nullable, Boolean

sys.path.append(r"C:\Program Files (x86)\Microsoft.NET\Primary Interop Assemblies\\")

# -----------------------------------------------------------------------------
# Try importing the Thorlabs CCS interop (64-bit)
# -----------------------------------------------------------------------------
SPECTROMETER_AVAILABLE = False
ERROR_MESSAGE = ""  # Always defined

try:
    clr.AddReference("Thorlabs.ccs.interop64")
    import Thorlabs.ccs.interop64  # .NET assembly
    from Thorlabs.ccs.interop64 import TLCCS

    SPECTROMETER_AVAILABLE = True

except Exception as e:
    TLCCS = None
    SPECTROMETER_AVAILABLE = False
    ERROR_MESSAGE = str(e)

# -----------------------------------------------------------------------------
# SpectrometerController class
# -----------------------------------------------------------------------------


class SpectrometerController:
    """SpectrometerController is a class that manages the connection and interaction with a spectrometer device.

    Attributes:
        DEVICE_ADDRESS (str): The USB address of the spectrometer device.

    Methods:
        connect():
            Attempt to connect to the spectrometer.

        disconnect():
            Disconnect the device.

        is_connected():
            Check if the spectrometer is currently connected.

        set_integration_time(t):
            Set the integration time for the spectrometer.

        acquire_wavelengths():
            Acquire wavelength data from the spectrometer.

        acquire_intensity():
            Acquire intensity data from the spectrometer.

        start_scan():
            Start a scan with the spectrometer.

        get_scan_data():
            Retrieve scan data from the spectrometer.
    """

    DEVICE_ADDRESS = "USB0::0x1313::0x8089::M00880635::RAW"

    def __init__(self):
        self.device = None
        self.connected = False

    def connect(self):
        """Attempt to connect to the spectrometer."""
        if self.connected:
            return True

        try:
            self.device = TLCCS(self.DEVICE_ADDRESS, Boolean(True), Boolean(True))
            self.connected = True
            return True

        except Exception as e:
            self.device = None
            self.connected = False
            raise RuntimeError(f"Could not connect to spectrometer: {e}")

    def disconnect(self):
        """Disconnect the device."""
        if self.connected:
            try:
                self.device = None
                self.connected = False
            except Exception as e:
                raise RuntimeError(f"Could not disconnect spectrometer: {e}")

    def is_connected(self):
        return self.connected

    def set_integration_time(self, t):
        """Set the integration time for the spectrometer."""
        if self.device is None:
            raise RuntimeError("Spectrometer not connected.")
        self.device.setIntegrationTime(Double(t))

    def acquire_wavelengths(self):
        N = 3648
        buffer = Array.CreateInstance(Double, N)

        # Try different DLL signatures
        try:
            # Signature 1: (ref short, double[])
            ref_code = Int16(0)
            self.device.getWavelengthData(ref_code, buffer)
            return np.asarray(buffer)
        except:
            pass

        try:
            # Signature 2: (ref short, double[], ref double, ref double)
            ref_code = Int16(0)
            ref_min = Double(0)
            ref_max = Double(0)
            self.device.getWavelengthData(ref_code, buffer, ref_min, ref_max)
            return np.asarray(buffer)
        except:
            pass

        raise RuntimeError(
            "Thorlabs DLL: no valid getWavelengthData() signature matched."
        )

    def acquire_intensity(self):
        """Acquire intensity data from the spectrometer."""
        scan = Array.CreateInstance(Double, 3648)
        self.device.startScan()
        self.device.getScanData(scan)
        return np.asarray(list(scan))

    def start_scan(self):
        """Start a scan with the spectrometer."""
        if self.device is None:
            raise RuntimeError("Spectrometer not connected.")
        self.device.startScan()

    def get_scan_data(self):
        """Retrieve scan data from the spectrometer."""
        scan = Array.CreateInstance(Double, 3648)

        try:
            # Signature 1: getScanData(double[])
            self.device.getScanData(scan)
            return np.asarray(scan)
        except:
            pass

        try:
            # Signature 2: getScanData(double[], ref short)
            ref_status = Int16(0)
            self.device.getScanData(scan, ref_status)
            return np.asarray(scan)
        except:
            pass

        raise RuntimeError("Thorlabs DLL: no valid getScanData() signature matched.")
