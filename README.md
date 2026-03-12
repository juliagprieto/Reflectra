# Reflectance Software

A complete Python-based tool for **thin-film optical reflectance analysis**, supporting:

- Acquisition of spectra from a Thorlabs CCS200 spectrometer  
- Loading of external reflectance, flake, and substrate spectra  
- Thin-film reflectance simulations using transfer-matrix formalism  
- Numerical aperture (NA) integration  
- Material dispersion from user-defined n(λ), k(λ) data  
- Multilayer fitting (up to 4 layers)  
- Wavelength range selection for localized fitting  
- Optional smoothing of experimental data  
- Visualization of experimental and simulated spectra  

This software accompanies the publication:

**“Unveiling buried air gaps and interface inhomogeneities in van der Waals stacks via micro-reflectance mapping” (to be updated)**  
Please cite the paper when using this tool.

---

## Features

### 1. Spectrometer Integration  
- Fully compatible with **Thorlabs CCS200**.  
- Requires installation of the official Thorlabs drivers.  
- Allows recording:  
  - Reference spectrum  
  - Flake/reflected spectrum  
  - Live acquisition mode  

### 2. File-Based Workflow  
You may bypass the spectrometer entirely and load:

- Flake/reflected spectrum  
- Reference spectrum  
- Already-corrected reflectance  

This makes the software suitable for post-processing previously recorded data.

### 3. Thin-Film Simulation Engine  
Implemented in `filmstack.py`, using:

- Full transfer-matrix method  
- Support for **arbitrary number of layers** (up to 4 GUI-configurable)  
- Material dispersion loaded from `refractive_index/*.txt`  
- Optional **NA integration**: if NA > 0, reflectance is computed as angular average  
- Unpolarized reflectance (default), with polarization support available internally  

### 4. Experimental Data Correction  
Experimental reflectance is computed as:
R_exp(λ) = I_flake(λ) / I_source(λ)
I_source(λ) = I_reference(λ) / R_substrate(λ)


### 5. Smoothing Options  
The user may choose:

- **None**  
- **Savitzky–Golay filter** (adjustable window and polynomial order in code)

Smoothing improves normalization and robustness of fitting.

### 6. Thickness Fitting  
The program can fit up to **4 layers simultaneously**, selected via checkboxes.

Based on:

- User-defined n(λ), k(λ)  
- Nonlinear least-squares fitting (`scipy.optimize.curve_fit`)  
- Parallel execution using a QThread worker  

Results are plotted and all fitted thicknesses are displayed.

### 7. Wavelength Selection (Zoom for Fitting)  
You may restrict the fitting interval by:

1. Pressing “Select Wavelength Range”  
2. Clicking two wavelengths in the lower graph  
3. The software crops all wavelength-dependent arrays and re-simulates  

Undo is also supported.

---

## Installation

### 1. Clone the repository
git clone https://github.com/juliagprieto/Reflectra.git

cd Reflectra


### 2. Install dependencies  
Recommended Python version: **3.9–3.11**
Run:
pip install -r requirements.txt

### 3. Install Thorlabs CCS200 drivers  
Follow instructions from the Thorlabs CCS200 support page.

### 4. Connecting a Thorlabs CCS Spectrometer

The software supports the Thorlabs CCS series spectrometers through the official Thorlabs .NET driver (Thorlabs.ccs.interop64).
Before using the spectrometer inside the application, you must:

  1. Install the CCS Software and Drivers from the Thorlabs website
  2. Ensure the device is recognized by the Thorlabs sample application
  3.Use the correct instrument ID for your CCS model

**Supported CCS Models**
Each CCS spectrometer family has a corresponding hexadecimal model identifier:
| Model  | Hex ID   |
| ------ | -------- |
| CCS100 | `0x8081` |
| CCS125 | `0x8083` |
| CCS150 | `0x8085` |
| CCS175 | `0x8087` |
| CCS200 | `0x8089` |

**Resource Name Format**
Thorlabs CCS devices use a VISA-style resource string to establish communication.
The general format is:
USB0::0x1313::<HEX_ID>::M<SERIAL_NUMBER>::RAW

Example for a CCS200 with serial number 12345678:
USB0::0x1313::0x8089::M12345678::RAW

The serial number can be viewed in:
  -The Thorlabs CCS sample application
  -The device label on your spectrometer

**Important Notes**
  -The software automatically handles the connection as long as the Thorlabs CCS driver is installed.
  -If the driver cannot be loaded, the reflectance analysis features will still work using imported spectra.
  -You must use the Thorlabs-provided driver version corresponding to your system architecture (64-bit).
  
---

## Running the Software

python main.py


---

## Directory Structure
/gui
main_window.py
reflectance_gui.ui

/hardware
spectrometer_controller.py

/workers
acquisition_worker.py
fitting_worker.py

/refractive_index
Si.txt
hBN.txt
<other materials>

/filmstack.py
/main.py
/LICENSE
/README.md
/CITATION.cff


---

## Adding New Materials

To add a new material:

1. Create a file:  
   `refractive_index/MaterialName.txt`

2. Format:
wavelength(µm) n k
0.400 2.1 0.01
0.410 2.09 0.01

3. The software automatically loads it and constructs cubic-spline n(λ), k(λ).

---

## How to Cite This Software

If you use this project in scientific work, please cite:
(CHANGE)
Or use GitHub’s “Cite this repository” button.

---

## License

This project is released under the **MIT License**.  
See the `LICENSE` file for full text.

---

## Contact

For questions, issues, or contributions, please open an Issue on GitHub.

