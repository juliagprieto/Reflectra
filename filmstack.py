import numpy as np


class ThinFilmStack:
    """
    Thin-film stack using 2x2 transfer-matrix formalism.
    Layers are specified from incidence side to substrate:
      - incident medium is implicit (default is air with n=1, k=0)
      - add layers with add_layer(n, k, d)
      - final substrate is implicit (last added layer is the substrate if you set d=0)
    """

    def __init__(self, incident_n=1.0, incident_k=0.0):
        self.incident_n = incident_n
        self.incident_k = incident_k
        self.layers = []  # each layer is dict {'n': callable_or_array, 'k': callable_or_array, 'd': float}

    def add_layer(self, n, k=0.0, d=0.0):
        """
        Add a layer.
        - n, k: scalar, array, or callable
        - d: thickness. If d is None, it becomes a free parameter.
        """
        if d is None:
            # mark this as unknown thickness
            param_id = f"param_d_{sum(1 for L in self.layers if L['d'] is None)}"
            d_entry = param_id
        else:
            d_entry = float(d)

        self.layers.append({"n": n, "k": k, "d": d_entry})

    # --- helpers to evaluate n,k at wavelength array ---
    @staticmethod
    def _evaluate_layer_param(p, wavelength):
        """Evaluate layer parameter p (n or k) at a given wavelength array."""
        if callable(p):
            return np.asarray(p(wavelength))
        else:
            arr = np.asarray(p)
            if np.isscalar(p):
                return np.full_like(wavelength, arr, dtype=float)
            elif arr.shape == wavelength.shape:
                return arr
            else:
                # fallback: attempt broadcasting
                try:
                    return np.broadcast_to(arr, wavelength.shape)
                except ValueError as e:
                    raise ValueError(
                        f"Cannot broadcast parameter with shape {arr.shape} to wavelength shape {wavelength.shape}: {e}"
                    )

    # --- Fresnel coefficients and matrices (vectorized in wavelength) ---
    @staticmethod
    def _fresnel_r_t(n_i, n_j, th_i, th_j, pol):
        """
        Compute r and t (arrays) for interface i->j for polarization 's' or 'p'.
        All args are arrays (or broadcastable) over wavelength.
        """
        if pol == "s":
            num_r = n_i * np.cos(th_i) - n_j * np.cos(th_j)
            den_r = n_i * np.cos(th_i) + n_j * np.cos(th_j)
            r = num_r / den_r
            t = 2 * n_i * np.cos(th_i) / den_r
        else:  # 'p'
            num_r = n_j * np.cos(th_i) - n_i * np.cos(th_j)
            den_r = n_j * np.cos(th_i) + n_i * np.cos(th_j)
            r = num_r / den_r
            t = 2 * n_i * np.cos(th_i) / (n_i * np.cos(th_j) + n_j * np.cos(th_i))
        return r, t

    @staticmethod
    def _interface_matrix(r, t):
        """Return 2x2 interface matrix D = (1/t) * [[1, r], [r, 1]] as shape (Nw,2,2)."""
        # r and t are arrays (Nw,)
        invt = 1.0 / t
        M = np.empty((r.size, 2, 2), dtype=complex)
        M[:, 0, 0] = invt
        M[:, 0, 1] = r * invt
        M[:, 1, 0] = r * invt
        M[:, 1, 1] = invt
        return M

    @staticmethod
    def _propagation_matrix(wavelength, n, d, theta):
        """
        Return propagation matrix P = [[exp(-i phi), 0], [0, exp(i phi)]] shaped (Nw,2,2).
        phi = 2*pi/wl * n * d * cos(theta)
        """
        phi = 2 * np.pi / wavelength * n * d * np.cos(theta)
        P = np.empty((n.size, 2, 2), dtype=complex)
        P[:, 0, 0] = np.exp(-1j * phi)
        P[:, 0, 1] = 0.0
        P[:, 1, 0] = 0.0
        P[:, 1, 1] = np.exp(1j * phi)
        return P

    # --- main reflectance routine ---
    def reflectance(
        self,
        wavelength,
        NA=0.0,
        n_angles=1000,
        polarization="unpolarized",
        params=None,
        normalize=False,
    ):
        """
        If params is provided, it substitutes thicknesses marked as unknown.

        Compute total reflectance of a multilayer stack over the specified wavelengths,
        integrating over all incidence angles within the illumination cone determined
        by the numerical aperture (NA).

        The computation uses the transfer-matrix method (TMM), supports s, p, and
        unpolarized illumination, and performs angular averaging with user-defined
        sampling density.

        Args:
            wavelength: 1D array-like
                Wavelength values (in nm or same units used in layer thickness).
            NA: float
                Numerical aperture (0 <= NA <= 1). Determines maximum angle as arcsin(NA).
            n_angles: int
                Number of discrete angular samples between 0 and theta_max.
            polarization: str
                's', 'p', or 'unpolarized'. If unpolarized, average of s and p.

        Returns:
            numpy.ndarray:
                Reflectance array with shape (len(wavelength),). Each value is between 0 and 1.
        """

        # Convert input wavelengths into a float NumPy array.
        wavelength = np.asarray(wavelength, dtype=float)
        Nw = wavelength.size  # Number of wavelengths

        # Prepare lists for n, k, and thickness d for every layer
        n_list = []
        k_list = []
        d_list = []

        # INCIDENT MEDIUM (first index)
        # n0 and k0 describe the optical properties of the ambient medium (usually air).
        n0 = self._evaluate_layer_param(
            self.incident_n, wavelength
        ) + 1j * self._evaluate_layer_param(self.incident_k, wavelength)

        # LOOP THROUGH ALL DECLARED LAYERS
        # Each layer has: real index n(λ), extinction k(λ), and thickness d.
        d_list = []
        unknown_index = 0

        for layer in self.layers:
            # Evaluate n,k normally
            n_arr = self._evaluate_layer_param(layer["n"], wavelength).astype(complex)
            k_arr = self._evaluate_layer_param(layer["k"], wavelength).astype(complex)
            n_complex = n_arr + 1j * k_arr

            n_list.append(n_complex)
            k_list.append(k_arr)

            # Resolve thickness (known or parameter)
            if isinstance(layer["d"], str) and layer["d"].startswith("param_d"):
                if params is None:
                    raise ValueError(
                        "reflectance() requires params for unknown thicknesses."
                    )
                d_val = float(params[unknown_index])
                unknown_index += 1
            else:
                d_val = float(layer["d"])

            d_list.append(d_val)

        # Sanity check: at least one layer (the substrate) must be provided.
        if len(n_list) == 0:
            raise ValueError(
                "No layers added. Add at least substrate layer with add_layer(..., d=0)."
            )

        # -------------------------------------------------------------------------
        # ANGULAR SAMPLING DEFINED BY NUMERICAL APERTURE
        # -------------------------------------------------------------------------

        # Maximum external angle in air: θ_max = arcsin(NA)
        # We clip to <1 to avoid numerical issues when NA = 1 exactly.
        theta_max = np.arcsin(np.clip(NA, 0.0, 0.999999))

        if n_angles < 2 or theta_max == 0.0:
            # No angular integration: just consider normal incidence
            theta_array = np.array([0.0])
            weights = np.array([1.0])

        else:
            # Uniform sampling of angles between normal incidence and θ_max
            theta_array = np.linspace(0.0, theta_max, n_angles)

            # Weighting scheme:
            j = np.arange(0, n_angles)
            weights = (2 * j - 1) / (n_angles**2)

            # Normalize weights to integrate to unity
            weights = weights / weights.sum()

        # Allocate array for reflectance over all wavelengths
        R_total = np.zeros(Nw, dtype=float)

        # -------------------------------------------------------------------------
        # MAIN ANGULAR LOOP
        # -------------------------------------------------------------------------
        # For each angle θ0, we compute s- and p-polarized total transfer matrices
        # for the entire multilayer stack, vectorized over all wavelengths.

        for th0, wgt in zip(theta_array, weights):
            # Input incidence angle for all wavelengths
            theta_i = np.full(Nw, th0, dtype=float)

            # Initialize global transfer matrices M_s and M_p for each wavelength.
            # Start with identity matrix for each λ: shape (Nw, 2, 2)
            M_s = np.tile(np.eye(2, dtype=complex)[None, :, :], (Nw, 1, 1))
            M_p = np.copy(M_s)

            # Current refractive index before hitting the first interface
            n_i = n0

            # ---------------------------------------------------------------------
            #   INTERFACE AND PROPAGATION LOOP THROUGH THE MULTILAYER STACK
            # ---------------------------------------------------------------------
            for idx, n_j in enumerate(n_list):
                # Compute angle inside the next medium via generalized Snell's law:
                # sin θ_j = (n_i / n_j) * sin θ_i
                # Note: n_i and n_j may be complex, so sin_arg is complex.
                sin_arg = n_i * np.sin(theta_i) / n_j

                # If this quantity is real, clip it to [-1, 1] to avoid NaNs.
                if np.isrealobj(sin_arg):
                    sin_arg = np.clip(sin_arg, -1.0, 1.0)

                # Compute refracted angle θ_j (possibly complex for absorbing media)
                theta_j = np.arcsin(sin_arg)

                # Fresnel reflection (r) and transmission (t) coefficients for s- and p-polarized light
                r_s, t_s = self._fresnel_r_t(n_i, n_j, theta_i, theta_j, pol="s")
                r_p, t_p = self._fresnel_r_t(n_i, n_j, theta_i, theta_j, pol="p")

                # Construct 2×2 interface transfer matrices for s and p waves
                D_s = self._interface_matrix(r_s, t_s)
                D_p = self._interface_matrix(r_p, t_p)

                # Propagation matrix at wavelength λ through thickness d (>0 means physical layer,
                # d=0 is interface-only, so propagation matrix is identity)
                d = d_list[idx]
                if d != 0.0:
                    P = self._propagation_matrix(wavelength, n_j, d, theta_j)
                else:
                    P = np.tile(np.eye(2, dtype=complex)[None, :, :], (Nw, 1, 1))

                # Update total transfer matrices:
                # M ← M · (D · P)
                M_s = np.matmul(M_s, np.matmul(D_s, P))
                M_p = np.matmul(M_p, np.matmul(D_p, P))

                # Prepare for next layer: transmitted medium becomes incident
                n_i = n_j
                theta_i = theta_j

            # ---------------------------------------------------------------------
            # EXTRACT REFLECTION COEFFICIENTS FROM FINAL TRANSFER MATRICES
            # ---------------------------------------------------------------------
            # TMM relation: r_total = M21 / M11
            # (Indices correspond to matrix rows/cols in 0-based indexing.)
            r_total_s = M_s[:, 1, 0] / M_s[:, 0, 0]
            r_total_p = M_p[:, 1, 0] / M_p[:, 0, 0]

            # Compute reflectance for this angle depending on polarization
            if polarization == "s":
                R_ang = np.abs(r_total_s) ** 2
            elif polarization == "p":
                R_ang = np.abs(r_total_p) ** 2
            else:
                # Unpolarized = average of s and p intensity reflectances
                R_ang = 0.5 * (np.abs(r_total_s) ** 2 + np.abs(r_total_p) ** 2)

            # Weighted accumulation over angles
            R_total += R_ang * wgt

        if normalize:
            R_total = R_total - np.min(R_total)
            R_total /= np.max(R_total)
        return R_total
