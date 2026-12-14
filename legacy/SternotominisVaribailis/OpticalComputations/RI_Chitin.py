import numpy as np
from pathlib import Path


wavelengths = np.arange(300, 901, 1) # [nm]

# Chitin refractive index fitted with Cauchy equation
A_Chitin = 1.517
B_Chitin = 8.80e3 # nm^2

n_chitin = A_Chitin + B_Chitin / (wavelengths ** 2)
k_chitin = np.zeros_like(n_chitin)  # Assuming negligible absorption in the visible range

output_path = "C:/Users/SchwarzN/OneDrive - Université de Fribourg/Institution/P6_Princeton/SternotominisVaribailis/OpticalComputations"
output_file = Path(output_path) / "ri_chitin.txt"

np.savetxt(
    output_file,
    np.column_stack((wavelengths, n_chitin, k_chitin)),
    delimiter="\t",
    header="Wavelength [nm]\tn_chitin\tk_chitin",
    comments="",
)