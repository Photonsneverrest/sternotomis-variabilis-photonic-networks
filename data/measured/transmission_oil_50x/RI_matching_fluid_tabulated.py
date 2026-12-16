import numpy as np
from pathlib import Path

# Cargille Laboratories Series A 1.55 at 689.3 nm and 25 °C
# Cauchy Equation at 25°C A + B/(λ^2) + C/(λ^4) (Wavelength in nm)
a = 1.527625e0
b = 7.0338e3
c = 2.5575050e8

# Measured thickness dependent transmittance
wavelength_nm = [355.0, 365.0, 406.0, 473.0, 532.0, 589.3,
                 632.8, 656.3, 790.0, 828.0, 981.0, 1310.0, 1550.0]

T_0p1mm = [77, 97, 99, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
thickness_0p1mm = 0.1  # mm

T_1mm = [7, 70, 92, 99, 100, 100, 100, 100, 100, 100, 100, 99, 98]
thickness_1mm = 1.0  # mm

T_1cm = [0, 3, 45, 91, 97, 98, 99, 100, 100, 100, 97, 90, 84]
thickness_1cm = 10  # mm

T_10cm = [0, 0, 0, 39, 71, 84, 91, 95, 98, 98, 73, 35, 18]
thickness_10cm = 100  # mm

# Calculate from Beer-Lambert Law: T = exp(-alpha * d) with alpha = 4 * pi * k / lambda
# For each thickness, we can calculate the extinction coefficient k
# k = -ln(T) / (4 * pi * d / lambda)
# where d is the thickness and lambda is the wavelength

def transmittance_to_k(T, thickness_cm, wavelength_nm):
    T = np.array(T, dtype=float)
    wavelength_nm = np.array(wavelength_nm, dtype=float)

    k = np.full_like(T, np.nan)

    mask = T > 0
    k[mask] = -np.log(T[mask] / 100) / (
        4 * np.pi * thickness_cm * 1e6 / wavelength_nm[mask]
    )

    return k

k_0p1mm = transmittance_to_k(T_0p1mm, thickness_0p1mm, wavelength_nm)
k_1mm   = transmittance_to_k(T_1mm,   thickness_1mm,   wavelength_nm)
k_1cm   = transmittance_to_k(T_1cm,   thickness_1cm,   wavelength_nm)
k_10cm  = transmittance_to_k(T_10cm,  thickness_10cm,  wavelength_nm)

# Plot the transmittance data on one axis and on a secondary y-axis plot the extinction coefficient k for each thickness
import matplotlib.pyplot as plt

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(wavelength_nm, T_0p1mm, 'o', label='0.1 mm', linestyle='-', linewidth=2)
ax1.plot(wavelength_nm, T_1mm, 's', label='1 mm', linestyle='-', linewidth=2)
ax1.plot(wavelength_nm, T_1cm, '^', label='1 cm', linestyle='-', linewidth=2)
ax1.plot(wavelength_nm, T_10cm, 'd', label='10 cm', linestyle='-', linewidth=2)
plt.xlabel('Wavelength [nm]')
plt.ylabel('Transmittance')
plt.legend(bbox_to_anchor=(0.2, 0.65), loc='upper left')
plt.grid(True)
# secondary y-axis for extinction coefficient k
ax2 = ax1.twinx()
ax2.plot(wavelength_nm, k_0p1mm, 'o', label='k 0.1 mm', color='blue', linestyle='--', linewidth=2)
ax2.plot(wavelength_nm, k_1mm, 's', label='k 1 mm', color='orange', linestyle='--', linewidth=2)
ax2.plot(wavelength_nm, k_1cm, '^', label='k 1 cm', color='green', linestyle='--', linewidth=2)
ax2.plot(wavelength_nm, k_10cm, 'd', label='k 10 cm', color='red', linestyle='--', linewidth=2)
ax2.set_ylabel('Extinction Coefficient [-]')
ax2.legend(bbox_to_anchor=(0.2, 0.35), loc='upper left')
# ax2.set_yscale('log')
ax2.set_ylim(-2e-7, 3e-6)
plt.xlim(450, 1600)
plt.title('Transmittance and Extinction Coefficient vs Wavelength')
plt.show()

# smoothen and interpolate, the k values from 473 nm to 1550 nm for k_1mm, k_1cm and k_10cm, take the average of the three k values for each wavlength and calculate the standard deviation
wavelengths_interp = np.arange(473, 1551, 1) # [nm]
k_1mm_interp = np.interp(wavelengths_interp, wavelength_nm, k_1mm)
k_1cm_interp = np.interp(wavelengths_interp, wavelength_nm, k_1cm)
k_10cm_interp = np.interp(wavelengths_interp, wavelength_nm, k_10cm)
k_avg = (k_1mm_interp + k_1cm_interp + k_10cm_interp) / 3
k_std = np.std([k_1mm_interp, k_1cm_interp, k_10cm_interp], axis=0)

# Plot the average k values with error bars representing the standard deviation
plt.figure(figsize=(10, 6))
plt.errorbar(wavelengths_interp, k_avg, yerr=k_std, label='Average k', color='blue', ecolor='lightgray', elinewidth=3, capsize=0)
plt.xlabel('Wavelength [nm]')
plt.ylabel('Extinction Coefficient [-]')
plt.legend()
plt.grid(True)
plt.show()

# 365 to 1550 nm as this range is approximately transparent for a thickness of 100 um
# Wavelength [nm]	n_real	n_imag
# columns separated by tab

wavelengths = np.arange(365, 1551, 1) # [nm]
n_real = a + b / (wavelengths ** 2) + c / (wavelengths ** 4)
# n_imag is the average k values for each wavelength, but we need to interpolate k_avg to match the wavelengths array
k_avg_interp = np.interp(wavelengths, wavelengths_interp, k_avg, left=0, right=0)
n_imag = k_avg_interp

output_path = "C:/Users/SchwarzN/OneDrive - Université de Fribourg/Institution/P6_Princeton/SternotominisVaribailis/OpticalComputations/Transmission"
output_file = Path(output_path) / "ri_fluid_155_tabulated.txt"

np.savetxt(
    output_file,
    np.column_stack((wavelengths, n_real, n_imag)),
    delimiter="\t",
    header="Wavelength [nm]\tn_real\tn_imag",
    comments="",
)