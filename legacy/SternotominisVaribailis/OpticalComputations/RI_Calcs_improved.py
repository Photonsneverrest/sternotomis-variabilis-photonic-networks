import numpy as np
import os
import matplotlib.pyplot as plt
from uncertainties import ufloat
from scipy.optimize import curve_fit
import sys
sys.path.append('C:/Users/SchwarzN/OneDrive - Université de Fribourg/Institution/Other/Scripts_and_HowTo')
import Optics_Functions as OF
from scipy.signal import find_peaks
import csv


color_DG = '#36808A'
color_DB = '#C47429'
color_T = '#9BD4B0'
color_Y = '#FADE8C'


# 1.) Read all transmittances of scales immersed in RI 1.55 oil

directory = r'C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\SternotominisVaribailis\OpticalComputations\Transmission'
subdirectory_DG = '20230726_Svar_DG'
subdirectory_DB = '20230726_Svar_O'
subdirectory_T = '20230726_Svar_T'
subdirectory_Y = '20230726_Svar_Y'
file_pattern_DG = '20230726_Svar_DG_50x_oil155_Transmission_{}.txt'
file_pattern_DB = '20230726_Svar_O_50x_oil155_Transmission_{}.txt'
file_pattern_T = '20230726_Svar_T_50x_oil155_Transmission_{}.txt'
file_pattern_Y = '20230726_Svar_Y_50x_oil155_Transmission_{}.txt'
num_files = 10  # Adjust the number of files accordingly
wavelengths = np.arange(360, 800.5, 0.5) # [nm]
# Extrapolate
wavelengths_extrapolated = np.linspace(wavelengths[0]-300, wavelengths[-1]+300, 1000) # [nm]

interpolated_transmittances_list_DG = []
interpolated_transmittances_list_DB = []
interpolated_transmittances_list_T = []
interpolated_transmittances_list_Y = []

for i in range(1, num_files + 1):
    file_path_DG = os.path.join(directory, subdirectory_DG, file_pattern_DG.format(i))
    file_path_DB = os.path.join(directory, subdirectory_DB, file_pattern_DB.format(i))
    file_path_T = os.path.join(directory, subdirectory_T, file_pattern_T.format(i))
    file_path_Y = os.path.join(directory, subdirectory_Y, file_pattern_Y.format(i))
    
    # Load data from the text file skipping the first 14 rows
    data_DG = np.loadtxt(file_path_DG, skiprows=14)
    data_DB = np.loadtxt(file_path_DB, skiprows=14)
    data_T = np.loadtxt(file_path_T, skiprows=14)
    data_Y = np.loadtxt(file_path_Y, skiprows=14)
    
    # Separate the data into wavelength and transmittance
    wavelength_DG = data_DG[:, 0]
    transmittance_DG = data_DG[:, 1]/100 # [%]
    wavelength_DB = data_DB[:, 0]
    transmittance_DB = data_DB[:, 1]/100 # [%]
    wavelength_T = data_T[:, 0]
    transmittance_T = data_T[:, 1]/100 # [%]
    wavelength_Y = data_Y[:, 0]
    transmittance_Y = data_Y[:, 1]/100 # [%]
    
    # Interpolate transmittance on the specified range
    interpolated_transmittance_DG = np.interp(wavelengths, wavelength_DG, transmittance_DG)
    interpolated_transmittance_DB = np.interp(wavelengths, wavelength_DB, transmittance_DB)
    interpolated_transmittance_T = np.interp(wavelengths, wavelength_T, transmittance_T)
    interpolated_transmittance_Y = np.interp(wavelengths, wavelength_Y, transmittance_Y)
    
    # Append the interpolated transmittance to the list
    interpolated_transmittances_list_DG.append(interpolated_transmittance_DG)
    interpolated_transmittances_list_DB.append(interpolated_transmittance_DB)
    interpolated_transmittances_list_T.append(interpolated_transmittance_T)
    interpolated_transmittances_list_Y.append(interpolated_transmittance_Y)

# Interpolated transmittance arrays
interpolated_transmittances_array_DG = np.array(interpolated_transmittances_list_DG)
interpolated_transmittances_array_DB = np.array(interpolated_transmittances_list_DB)
interpolated_transmittances_array_T = np.array(interpolated_transmittances_list_T)
interpolated_transmittances_array_Y = np.array(interpolated_transmittances_list_Y)

# Calculate mean value and standard deviation
transmittance_mean_DG = np.mean(interpolated_transmittances_array_DG, axis=0)
transmittance_std_DG = np.std(interpolated_transmittances_array_DG, axis=0, ddof=1)  # Use ddof=1 for sample standard deviation
transmittance_mean_DB = np.mean(interpolated_transmittances_array_DB, axis=0)
transmittance_std_DB = np.std(interpolated_transmittances_array_DB, axis=0, ddof=1)  # Use ddof=1 for sample standard deviation
transmittance_mean_T = np.mean(interpolated_transmittances_array_T, axis=0)
transmittance_std_T = np.std(interpolated_transmittances_array_T, axis=0, ddof=1)  # Use ddof=1 for sample standard deviation
transmittance_mean_Y = np.mean(interpolated_transmittances_array_Y, axis=0)
transmittance_std_Y = np.std(interpolated_transmittances_array_Y, axis=0, ddof=1)  # Use ddof=1 for sample standard deviation

# Plot transmittances with error bars
plt.figure(figsize=(10, 6))
# for i in range(num_files):
    # plt.plot(wavelengths, interpolated_transmittances_array_DG[i], label = f'File {i+1}')

plt.errorbar(wavelengths, transmittance_mean_DG*100, yerr=transmittance_std_DG*100, fmt='-', label = 'DG', errorevery=15, color = color_DG, capsize=5)
plt.errorbar(wavelengths, transmittance_mean_DB*100, yerr=transmittance_std_DB*100, fmt='-', label = 'DB', errorevery=15, color = color_DB, capsize=5)
plt.errorbar(wavelengths, transmittance_mean_T*100, yerr=transmittance_std_T*100, fmt='-', label = 'T', errorevery=15, color = color_T, capsize=5)
plt.errorbar(wavelengths, transmittance_mean_Y*100, yerr=transmittance_std_Y*100, fmt='-', label = 'Y', errorevery=15, color = color_Y, capsize=5)

# Plot a horizontal line at y = 0
plt.axhline(y=100, color='k', linestyle=':', linewidth=2.5, label='_')

plt.xlim(np.min(wavelengths), np.max(wavelengths))
plt.ylim(30,105)
plt.title('Transmittances in RI-matched fluid (n = 1.55)')
plt.xlabel('Wavelength [nm]')
plt.ylabel('Transmittance [%]')
plt.legend()
plt.show()
# %%
# 2.) Compute absorbance
D_DG_list = []
D_DB_list = []
D_T_list = []
D_Y_list = []
for i in range(0, num_files):
    D_DG = -np.log10(interpolated_transmittances_array_DG[i])
    D_DB = -np.log10(interpolated_transmittances_array_DB[i])
    D_T = -np.log10(interpolated_transmittances_array_T[i])
    D_Y = -np.log10(interpolated_transmittances_array_Y[i])
    
    D_DG_list.append(D_DG)
    D_DB_list.append(D_DB)
    D_T_list.append(D_T)
    D_Y_list.append(D_Y)

# Absorbance arrays
D_DG_array = np.array(D_DG_list)
D_DB_array = np.array(D_DB_list)
D_T_array = np.array(D_T_list)
D_Y_array = np.array(D_Y_list)

# Calculate mean value and standard deviation
D_DG_mean = np.mean(D_DG_array, axis = 0)
D_DG_std = np.std(D_DG_array, axis = 0, ddof=1)
D_DB_mean = np.mean(D_DB_array, axis = 0)
D_DB_std = np.std(D_DB_array, axis = 0, ddof=1)
# D_DB = ufloat(D_DB_mean, D_DB_std)
D_T_mean = np.mean(D_T_array, axis = 0)
D_T_std = np.std(D_T_array, axis = 0, ddof=1)
# D_T = ufloat(D_T_mean, D_T_std)
D_Y_mean = np.mean(D_Y_array, axis = 0)
D_Y_std = np.std(D_Y_array, axis = 0, ddof=1)
# D_Y = ufloat(D_Y_mean, D_Y_std)

# molar extinction coefficient of melanin with fit values from:
# "Sexual Dichromatism of the Damselfly Calopteryx japonica Caused by a Melanin-Chitin Multilayer in the Male Wing Veins
# Doekele G. Stavenga ,Hein L. Leertouwer,Takahiko Hariyama,Hans A. De Raedt,Bodo D. Wilts"

# epsilon = epsilon_0*exp(-lambda/lambda_m)
# Eumelanin
epsilon_0_EM = 2.45 # um^-1M^-1
lambda_m_EM = 175 # nm
# Pheomelanin
epsilon_0_PM = 11.2 # um^-1M^-1
lambda_m_PM = 115 # nm


# Absorbance fit
def exponential_decay_EM(lambda_, D_0):
    return D_0 * np.exp(-lambda_ / lambda_m_EM)
def exponential_decay_PM(lambda_, D_0):
    return D_0 * np.exp(-lambda_ / lambda_m_PM)

# Fit the function to the data assuming eumelanin
initial_guess = [0.5]  # Initial guess for parameters [D_0, lambda_m]
D_0_EM_DG, _ = curve_fit(exponential_decay_EM, wavelengths, D_DG_mean, p0=initial_guess) # use argument for standard deviation sigma = D_DG_std
D_0_EM_DB, _ = curve_fit(exponential_decay_EM, wavelengths, D_DB_mean, p0=initial_guess)
D_0_EM_T, _ = curve_fit(exponential_decay_EM, wavelengths, D_T_mean, p0=initial_guess)
D_0_EM_Y, _ = curve_fit(exponential_decay_EM, wavelengths, D_Y_mean, p0=initial_guess)

# Generate fitted curve
D_fit_EM_DG = exponential_decay_EM(wavelengths, D_0_EM_DG)
D_fit_EM_DB = exponential_decay_EM(wavelengths, D_0_EM_DB)
D_fit_EM_T = exponential_decay_EM(wavelengths, D_0_EM_T)
D_fit_EM_Y = exponential_decay_EM(wavelengths, D_0_EM_Y)

# Fit the function to the data assuming pheomelanin
D_0_PM_DG, _ = curve_fit(exponential_decay_PM, wavelengths, D_DG_mean, p0=initial_guess) # use argument for standard deviation sigma = D_DG_std
D_0_PM_DB, _ = curve_fit(exponential_decay_PM, wavelengths, D_DB_mean, p0=initial_guess)
D_0_PM_T, _ = curve_fit(exponential_decay_PM, wavelengths, D_T_mean, p0=initial_guess)
D_0_PM_Y, _ = curve_fit(exponential_decay_PM, wavelengths, D_Y_mean, p0=initial_guess)

# Generate fitted curve
D_fit_PM_DG = exponential_decay_PM(wavelengths, D_0_PM_DG)
D_fit_PM_DB = exponential_decay_PM(wavelengths, D_0_PM_DB)
D_fit_PM_T = exponential_decay_PM(wavelengths, D_0_PM_T)
D_fit_PM_Y = exponential_decay_PM(wavelengths, D_0_PM_Y)

def calculate_rmse(y_true, y_pred):
    # Ensure the input arrays have the same length
    if len(y_true) != len(y_pred):
        raise ValueError("Input arrays must have the same length.")
    # Calculate the squared differences
    squared_diff = (y_true - y_pred)**2
    # Calculate the mean of squared differences
    mean_squared_diff = np.mean(squared_diff)
    # Calculate the RMSE
    rmse = np.sqrt(mean_squared_diff)
    return rmse


if calculate_rmse(D_DG_mean, D_fit_EM_DG) < calculate_rmse(D_DG_mean, D_fit_PM_DG):
    D_0_DG = D_0_EM_DG
    print(f'Eumelanin for DG with RMSE = {calculate_rmse(D_DG_mean, D_fit_EM_DG)}')
else:
    D_0_DG = D_0_PM_DG
    print(f'Pheomelanin for DG with RMSE = {calculate_rmse(D_DG_mean, D_fit_PM_DG)}')
if calculate_rmse(D_DB_mean, D_fit_EM_DB) < calculate_rmse(D_DB_mean, D_fit_PM_DB):
    D_0_DB = D_0_EM_DB
    print(f'Eumelanin for DB with RMSE = {calculate_rmse(D_DB_mean, D_fit_EM_DB)}')
else:
    D_0_DB = D_0_PM_DB
    print(f'Pheomelanin for DB with RMSE = {calculate_rmse(D_DB_mean, D_fit_PM_DB)}')
if calculate_rmse(D_T_mean, D_fit_EM_T) < calculate_rmse(D_T_mean, D_fit_PM_T):
    D_0_T = D_0_EM_T
    print(f'Eumelanin for T with RMSE = {calculate_rmse(D_T_mean, D_fit_EM_T)}')
else:
    D_0_T = D_0_PM_T
    print(f'Pheomelanin for T with RMSE = {calculate_rmse(D_T_mean, D_fit_PM_T)}')
if calculate_rmse(D_Y_mean, D_fit_EM_Y) < calculate_rmse(D_Y_mean, D_fit_PM_Y):
    D_0_Y = D_0_EM_Y
    print(f'Eumelanin for Y with RMSE = {calculate_rmse(D_Y_mean, D_fit_EM_Y)}')
else:
    D_0_Y = D_0_PM_Y
    print(f'Pheomelanin for Y with RMSE = {calculate_rmse(D_Y_mean, D_fit_PM_Y)}')  

# Plot absorbances
plt.figure(figsize=(10, 6))

# Eumelanin/Pheomelanin Fit
# plt.plot(wavelengths,D_fit_PM_DG, color=color_DG, linestyle=':', linewidth=2.5, label='DG PM fit')
# plt.plot(wavelengths,D_fit_EM_DB, color=color_DB, linestyle=':', linewidth=2.5, label='DB EM fit')
# plt.plot(wavelengths,D_fit_PM_T, color=color_T, linestyle=':', linewidth=2.5, label='T PM fit')
# plt.plot(wavelengths,D_fit_PM_Y, color=color_Y, linestyle=':', linewidth=2.5, label='Y PM fit')
# With error bars
plt.errorbar(wavelengths, D_DG_mean, yerr=D_DG_std, fmt='-', label = 'DG', errorevery=15, color = color_DG, capsize=5)
plt.errorbar(wavelengths, D_DB_mean, yerr=D_DB_std, fmt='-', label = 'DB', errorevery=15, color = color_DB, capsize=5)
plt.errorbar(wavelengths, D_T_mean, yerr=D_T_std, fmt='-', label = 'T', errorevery=15, color = color_T, capsize=5)
plt.errorbar(wavelengths, D_Y_mean, yerr=D_Y_std, fmt='-', label = 'Y', errorevery=15, color = color_Y, capsize=5)


plt.xlim(np.min(wavelengths), np.max(wavelengths))
plt.ylim(0, None)
plt.title('Transmission lightmicroscope with scales in RI matched fluid')
plt.xlabel('Wavelength [nm]')
plt.ylabel('Absorbance')
plt.legend()
plt.savefig('Absorbance_Scales_Fit.png', dpi=300)
plt.show()
# %%
# 3.) Compute imaginary refractive indices

# Volume fraction densities of lower tomography halfs
# ! find more accurate volume fraction through advanced imagine processing (autocorrelation between binary and original image), taking compression due to ion radiation (electron beam) into account and take sensitivity analysis into account
rho_DB = 0.38979
rho_DG = 0.38626
rho_T = 0.36481
rho_Y = 0.3368

# Thicknesses
t_array_DG = np.array([3.075,3.322,3.473,3.218,3.257,3.547,4.031,3.28,3.465,3.826,3.396,2.657]) # um
t_array_T = np.array([5.306,4.63,4.63,5.596,2.717,5.074,4.041,4.091,4.662,4.569,5.356,4.024]) # um
t_array_Y = np.array([7.264,6.58,7.955,6.22,9.584,6.001,4.883,4.535,5.726,5.976,6.832,5.639]) # um
t_array_DB = np.array([5.251,5.651,5.187,6.2,5.612,6.085,2.936,4.404,5.183,5.233,4.879,3.488]) # um


t_DG = ufloat(np.mean(t_array_DG), np.std(t_array_DG, ddof=1)) # um
t_DB = ufloat(np.mean(t_array_DB), np.std(t_array_DB, ddof=1)) # um
t_T = ufloat(np.mean(t_array_T), np.std(t_array_T, ddof=1)) # um
t_Y = ufloat(np.mean(t_array_Y), np.std(t_array_Y, ddof=1)) # um

# effective thickness 
d_DG = rho_DG*t_DG  # um
d_DB = rho_DB*t_DB  # um
d_T = rho_T*t_T  # um
d_Y = rho_Y*t_Y  # um

# Imaginary refractive index kappa
kappa_DG = []
kappa_DB = []
kappa_T = []
kappa_Y = []
# Use propagation of uncertainty of thickness and absorbance measure. Apply also uncertainty on volume fraction!
for i in range(wavelengths.size):
    kappa_DG.append(ufloat(D_DG_mean[i], D_DG_std[i])*wavelengths[i]*1e-3/(4*np.pi*d_DG*np.log10(np.exp(1))))
    kappa_DB.append(ufloat(D_DB_mean[i], D_DB_std[i])*wavelengths[i]*1e-3/(4*np.pi*d_DB*np.log10(np.exp(1))))
    kappa_T.append(ufloat(D_T_mean[i], D_T_std[i])*wavelengths[i]*1e-3/(4*np.pi*d_T*np.log10(np.exp(1))))
    kappa_Y.append(ufloat(D_Y_mean[i], D_Y_std[i])*wavelengths[i]*1e-3/(4*np.pi*d_Y*np.log10(np.exp(1))))

# Seperate mean from std value for kappa
n_I_DG_mean = []
n_I_DG_std = []
n_I_DB_mean = []
n_I_DB_std = []
n_I_T_mean = []
n_I_T_std = []
n_I_Y_mean = []
n_I_Y_std = []
for i in range(wavelengths.size):
    n_I_DG_mean.append(kappa_DG[i].n)
    n_I_DG_std.append(kappa_DG[i].s)
    n_I_DB_mean.append(kappa_DB[i].n)
    n_I_DB_std.append(kappa_DB[i].s)
    n_I_T_mean.append(kappa_T[i].n)
    n_I_T_std.append(kappa_T[i].s)
    n_I_Y_mean.append(kappa_Y[i].n)
    n_I_Y_std.append(kappa_Y[i].s)

# Convert once to one-dimensional NumPy arrays for fitting, plotting, and saving.
n_I_DG_mean = np.asarray(n_I_DG_mean, dtype=float)
n_I_DG_std = np.asarray(n_I_DG_std, dtype=float)
n_I_DB_mean = np.asarray(n_I_DB_mean, dtype=float)
n_I_DB_std = np.asarray(n_I_DB_std, dtype=float)
n_I_T_mean = np.asarray(n_I_T_mean, dtype=float)
n_I_T_std = np.asarray(n_I_T_std, dtype=float)
n_I_Y_mean = np.asarray(n_I_Y_mean, dtype=float)
n_I_Y_std = np.asarray(n_I_Y_std, dtype=float)

# Make Lorentzian fit
def lorentzian(x, x0, gamma, A):
    return A * (gamma**2 / ((x - x0)**2 + gamma**2))


def sum_of_lorentzians(x, x01, gamma1, A1, x02, gamma2, A2):
    return (lorentzian(x, x01, gamma1, A1)
            + lorentzian(x, x02, gamma2, A2))


def prepare_sigma(sigma):
    """Return finite, strictly positive uncertainties for curve_fit."""
    sigma = np.asarray(sigma, dtype=float).copy()
    valid = np.isfinite(sigma) & (sigma > 0)
    if not np.any(valid):
        raise ValueError("No finite positive uncertainty values are available.")
    sigma[~valid] = np.min(sigma[valid])
    return sigma


def peak_initial_guess(x, y):
    """Construct a robust [centre, width, amplitude] initial guess."""
    y = np.asarray(y, dtype=float)
    peak_index = int(np.nanargmax(y))
    return [float(x[peak_index]), 50.0, max(float(y[peak_index]), 1e-8)]


def fit_lorentzian_with_sensitivity(x, y, y_std):
    """Weighted nominal fit plus fits to y +/- one propagated SD.

    The lower and upper fits form a sensitivity envelope. They are not
    treated as independent measurements.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = prepare_sigma(y_std)
    p0 = peak_initial_guess(x, y)
    lower_data = np.clip(y - sigma, 0.0, None)
    upper_data = y + sigma
    bounds = ([0.0, np.finfo(float).eps, 0.0],
              [np.inf, np.inf, np.inf])

    popt, pcov = curve_fit(
        lorentzian, x, y, p0=p0, sigma=sigma,
        absolute_sigma=True, bounds=bounds, maxfev=50000
    )
    popt_lower, _ = curve_fit(
        lorentzian, x, lower_data, p0=popt, sigma=sigma,
        absolute_sigma=True, bounds=bounds, maxfev=50000
    )
    popt_upper, _ = curve_fit(
        lorentzian, x, upper_data, p0=popt, sigma=sigma,
        absolute_sigma=True, bounds=bounds, maxfev=50000
    )
    return popt, pcov, popt_lower, popt_upper


def sensitivity_uncertainty(nominal, lower_curve, upper_curve):
    """Symmetric nonnegative envelope around a nominal fitted curve."""
    nominal = np.asarray(nominal, dtype=float)
    lower_curve = np.asarray(lower_curve, dtype=float)
    upper_curve = np.asarray(upper_curve, dtype=float)
    return np.maximum(np.abs(nominal - lower_curve),
                      np.abs(upper_curve - nominal))


popt_DG, pcov_DG, popt_DG_mStd, popt_DG_pStd = fit_lorentzian_with_sensitivity(
    wavelengths, n_I_DG_mean, n_I_DG_std
)
popt_DB, pcov_DB, popt_DB_mStd, popt_DB_pStd = fit_lorentzian_with_sensitivity(
    wavelengths, n_I_DB_mean, n_I_DB_std
)
popt_T, pcov_T, popt_T_mStd, popt_T_pStd = fit_lorentzian_with_sensitivity(
    wavelengths, n_I_T_mean, n_I_T_std
)
popt_Y, pcov_Y, popt_Y_mStd, popt_Y_pStd = fit_lorentzian_with_sensitivity(
    wavelengths, n_I_Y_mean, n_I_Y_std
)

# Optional two-Lorentzian fit for the yellow sample, retained for comparison.
y_peak = peak_initial_guess(wavelengths, n_I_Y_mean)
initial_guess_Y2 = y_peak + [y_peak[0], y_peak[1], y_peak[2] / 2]
popt_Y_2, _ = curve_fit(
    sum_of_lorentzians, wavelengths, n_I_Y_mean,
    p0=initial_guess_Y2, maxfev=50000
)

# Generate fitted curve
n_I_DG_fit = lorentzian(wavelengths_extrapolated, popt_DG[0], popt_DG[1], popt_DG[2])
n_I_DG_fit_mStd = lorentzian(wavelengths_extrapolated, popt_DG_mStd[0], popt_DG_mStd[1], popt_DG_mStd[2])
n_I_DG_fit_pStd = lorentzian(wavelengths_extrapolated, popt_DG_pStd[0], popt_DG_pStd[1], popt_DG_pStd[2])
n_I_DB_fit = lorentzian(wavelengths_extrapolated, popt_DB[0], popt_DB[1], popt_DB[2])
n_I_DB_fit_mStd = lorentzian(wavelengths_extrapolated, popt_DB_mStd[0], popt_DB_mStd[1], popt_DB_mStd[2])
n_I_DB_fit_pStd = lorentzian(wavelengths_extrapolated, popt_DB_pStd[0], popt_DB_pStd[1], popt_DB_pStd[2])
n_I_T_fit = lorentzian(wavelengths_extrapolated, popt_T[0], popt_T[1], popt_T[2])
n_I_T_fit_mStd = lorentzian(wavelengths_extrapolated, popt_T_mStd[0], popt_T_mStd[1], popt_T_mStd[2])
n_I_T_fit_pStd = lorentzian(wavelengths_extrapolated, popt_T_pStd[0], popt_T_pStd[1], popt_T_pStd[2])
n_I_Y_fit = lorentzian(wavelengths_extrapolated, popt_Y[0], popt_Y[1], popt_Y[2])
n_I_Y_fit_mStd = lorentzian(wavelengths_extrapolated, popt_Y_mStd[0], popt_Y_mStd[1], popt_Y_mStd[2])
n_I_Y_fit_pStd = lorentzian(wavelengths_extrapolated, popt_Y_pStd[0], popt_Y_pStd[1], popt_Y_pStd[2])
n_I_Y_fit_2 = sum_of_lorentzians(wavelengths_extrapolated, popt_Y_2[0], popt_Y_2[1], popt_Y_2[2], popt_Y_2[3], popt_Y_2[4], popt_Y_2[5])

# Uncertainty arrays on the same 1000-point grid as the extrapolated fits.
n_I_DG_std_extrapolated = sensitivity_uncertainty(n_I_DG_fit, n_I_DG_fit_mStd, n_I_DG_fit_pStd)
n_I_DB_std_extrapolated = sensitivity_uncertainty(n_I_DB_fit, n_I_DB_fit_mStd, n_I_DB_fit_pStd)
n_I_T_std_extrapolated = sensitivity_uncertainty(n_I_T_fit, n_I_T_fit_mStd, n_I_T_fit_pStd)
n_I_Y_std_extrapolated = sensitivity_uncertainty(n_I_Y_fit, n_I_Y_fit_mStd, n_I_Y_fit_pStd)

# Plot imaginary refractive indices
plt.figure(figsize=(5, 4))
# plt.errorbar(wavelengths, n_I_DG_mean, yerr=n_I_DG_std, fmt='-', label = 'B', errorevery=15, color = color_DG, capsize=5)
# plt.errorbar(wavelengths, n_I_DB_mean, yerr=n_I_DB_std, fmt='-', label = 'O', errorevery=15, color = color_DB, capsize=5)
# plt.errorbar(wavelengths, n_I_T_mean, yerr=n_I_T_std, fmt='-', label = 'G', errorevery=15, color = color_T, capsize=5)
# plt.errorbar(wavelengths, n_I_Y_mean, yerr=n_I_Y_std, fmt='-', label = 'Y', errorevery=15, color = color_Y, capsize=5)
alpha = 0.3
linestyle = '-'
linewidth = 2
plt.plot(wavelengths, n_I_DG_mean, label='B', color=color_DG, linestyle=linestyle, linewidth=linewidth)
plt.fill_between(wavelengths, n_I_DG_mean - n_I_DG_std, n_I_DG_mean + n_I_DG_std, color=color_DG, alpha=alpha)
plt.plot(wavelengths, n_I_DB_mean, label='O', color=color_DB, linestyle=linestyle, linewidth=linewidth)
plt.fill_between(wavelengths, n_I_DB_mean - n_I_DB_std, n_I_DB_mean + n_I_DB_std, color=color_DB, alpha=alpha)
plt.plot(wavelengths, n_I_T_mean, label='G', color=color_T, linestyle=linestyle, linewidth=linewidth)
plt.fill_between(wavelengths, n_I_T_mean - n_I_T_std, n_I_T_mean + n_I_T_std, color=color_T, alpha=alpha)
plt.plot(wavelengths, n_I_Y_mean, label='Y', color=color_Y, linestyle=linestyle, linewidth=linewidth)
plt.fill_between(wavelengths, n_I_Y_mean - n_I_Y_std, n_I_Y_mean + n_I_Y_std, color=color_Y, alpha=alpha)


# plt.plot(wavelengths, n_I_DG_mean, label = 'DG', color = color_DG)
# plt.plot(wavelengths, n_I_DB_mean, label = 'DB', color = color_DB)
# plt.plot(wavelengths, n_I_T_mean, label = 'T', color = color_T)
# plt.plot(wavelengths, n_I_Y_mean, label = 'Y', color = color_Y)

# plot lorentzian fit
linestyle = ':'
linewidth = 3
plt.plot(wavelengths_extrapolated, n_I_DG_fit, label = 'Lorentzian fit', color = color_DG, linestyle=linestyle, linewidth=linewidth)
# plt.plot(wavelengths_extrapolated, n_I_DG_fit_mStd, color = color_DG, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
# plt.plot(wavelengths_extrapolated, n_I_DG_fit_pStd, color = color_DG, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
plt.plot(wavelengths_extrapolated, n_I_DB_fit, label = 'Lorentzian fit', color = color_DB, linestyle=linestyle, linewidth=linewidth)
# plt.plot(wavelengths_extrapolated, n_I_DB_fit_mStd, color = color_DB, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
# plt.plot(wavelengths_extrapolated, n_I_DB_fit_pStd, color = color_DB, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
plt.plot(wavelengths_extrapolated, n_I_T_fit, label = 'Lorentzian fit', color = color_T, linestyle=linestyle, linewidth=linewidth)
# plt.plot(wavelengths_extrapolated, n_I_T_fit_mStd, color = color_T, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
# plt.plot(wavelengths_extrapolated, n_I_T_fit_pStd, color = color_T, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
plt.plot(wavelengths_extrapolated, n_I_Y_fit, label = 'Lorentzian fit', color = color_Y, linestyle=linestyle, linewidth=linewidth)
# plt.plot(wavelengths_extrapolated, n_I_Y_fit_mStd, color = color_Y, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
# plt.plot(wavelengths_extrapolated, n_I_Y_fit_pStd, color = color_Y, linestyle=linestyle, linewidth=linewidth, alpha=0.5)
# plt.plot(wavelengths_extrapolated, n_I_Y_fit_2, label = '2 Lorentzian fit', color = color_Y, linestyle='--', linewidth=linewidth)

# plt.plot(wavelengths_extrapolated, n_I_DG_extrapolated, label = 'DG', color = color_DG, linestyle=':', linewidth=2.5)
# plt.plot(wavelengths_extrapolated, n_I_DB_extrapolated, label = 'DB', color = color_DB, linestyle=':', linewidth=2.5)
# plt.plot(wavelengths_extrapolated, n_I_T_extrapolated, label = 'T', color = color_T, linestyle=':', linewidth=2.5)
# plt.plot(wavelengths_extrapolated, n_I_Y_extrapolated, label = 'Y', color = color_Y, linestyle=':', linewidth=2.5)

plt.xlabel('Wavelength [nm]')
plt.ylabel(r'$\Im$(n)')
plt.xlim(300,800)
plt.ylim(0, 0.0175)
# plt.title('Imaginary Refractive Indices')
plt.legend()
plt.savefig('Imaginary_Refractive_Indices_Scales.png', dpi=300, bbox_inches='tight', pad_inches=0.1, transparent=True)
plt.show()
# %%
# 4a.) Compute real refractive indices through melanin fitting
# Compute concentrations of melanin
# Eumelanin
C_EM_DG = D_0_EM_DG/(epsilon_0_EM*d_DG) # M
C_EM_DB = D_0_EM_DB/(epsilon_0_EM*d_DB) # M
C_EM_T = D_0_EM_T/(epsilon_0_EM*d_T) # M
C_EM_Y = D_0_EM_Y/(epsilon_0_EM*d_Y) # M
# Pheomelanin
C_PM_DG = D_0_PM_DG/(epsilon_0_PM*d_DG) # M
C_PM_DB = D_0_PM_DB/(epsilon_0_PM*d_DB) # M
C_PM_T = D_0_PM_T/(epsilon_0_PM*d_T) # M
C_PM_Y = D_0_PM_Y/(epsilon_0_PM*d_Y) # M

print('Eumelanin concentration for DG, DB, T resp. Y in [M]', C_EM_DG, C_EM_DB, C_EM_T, C_EM_Y)

# Chitin refractive index fitted with Cauchy equation
A_Chitin = 1.517
B_Chitin = 8.80e3 # nm^2
n_chitin = OF.cauchy(wavelengths, A_Chitin, B_Chitin)
# Chitin with extended wavelength range
n_chitin_extended = OF.cauchy(wavelengths_extrapolated, A_Chitin, B_Chitin)

eta_melanin = 1.35e-2 # [M^-1] fit constant from paper

# Here a simple constant proportional to the melanin concentation is added to the refractive index of chitin. Shouldnt we rather use a proper refractive index model?
n_R_DG = n_chitin+eta_melanin*C_EM_DG
n_R_DB = n_chitin+eta_melanin*C_EM_DB
n_R_T = n_chitin+eta_melanin*C_EM_T
n_R_Y = n_chitin+eta_melanin*C_EM_Y

# Seperate mean from std value
n_R_DG_mean = []
n_R_DG_std = []
n_R_DB_mean = []
n_R_DB_std = []
n_R_T_mean = []
n_R_T_std = []
n_R_Y_mean = []
n_R_Y_std = []
for i in range(wavelengths.size):
    n_R_DG_mean.append(n_R_DG[i].n)
    n_R_DG_std.append(n_R_DG[i].s)
    n_R_DB_mean.append(n_R_DB[i].n)
    n_R_DB_std.append(n_R_DB[i].s)
    n_R_T_mean.append(n_R_T[i].n)
    n_R_T_std.append(n_R_T[i].s)
    n_R_Y_mean.append(n_R_Y[i].n)
    n_R_Y_std.append(n_R_Y[i].s)

# Plot refractive indices
fig, ax1 = plt.subplots()

ax1.errorbar(wavelengths, n_R_DG_mean, yerr=n_R_DG_std, fmt='-', label = 'DG', errorevery=15, color = color_DG, capsize=5)
ax1.errorbar(wavelengths, n_R_DB_mean, yerr=n_R_DB_std, fmt='-', label = 'DB', errorevery=15, color = color_DB, capsize=5)
ax1.errorbar(wavelengths, n_R_T_mean, yerr=n_R_T_std, fmt='-', label = 'T', errorevery=15, color = color_T, capsize=5)
ax1.errorbar(wavelengths, n_R_Y_mean, yerr=n_R_Y_std, fmt='-', label = 'Y', errorevery=15, color = color_Y, capsize=5)
ax1.plot(wavelengths, n_chitin, label = 'Chitin', color = 'black')

ax1.set_xlabel('Wavelength [nm]')
ax1.set_ylabel('n_real', color='blue')
ax1.tick_params('y', colors='blue')

# Create a twin Axes for n_i
ax2 = ax1.twinx()

# ax2.errorbar(wavelengths, n_I_DG_mean, yerr=n_I_DG_std, fmt=':', label = 'DG', errorevery=15, color = color_DG, capsize=5)
# ax2.errorbar(wavelengths, n_I_DB_mean, yerr=n_I_DB_std, fmt=':', label = 'DB', errorevery=15, color = color_DB, capsize=5)
# ax2.errorbar(wavelengths, n_I_T_mean, yerr=n_I_T_std, fmt=':', label = 'T', errorevery=15, color = color_T, capsize=5)
# ax2.errorbar(wavelengths, n_I_Y_mean, yerr=n_I_Y_std, fmt=':', label = 'Y', errorevery=15, color = color_Y, capsize=5)

ax2.set_ylabel('n_imaginary', color='red')
ax2.tick_params('y', colors='red')

# Add legend
ax1.legend(loc='upper left')
# ax2.legend(loc='upper right')

# Set the title
plt.title("Refractive Indices through melanin\nfit and chitin as base material")

plt.savefig('Refractive_Indices_ChitinFit_Scales.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
# 4b.) Compute real refractive indices through KramersKronig

# Series A (1.460-1.640)
# https://www.cargille.com/available-refractive-indices-sds-datasheets/
# Index matchning oil A1.55
A_oil = 1.527625
B_oil = 7.0338e3
C_oil = 2.5575050e8
n_oil_extended = OF.cauchy(wavelengths_extrapolated, A_oil, B_oil, C_oil) # Index matching oil

# Index matchning oil A1.542
A_A542 = 1.520541
B_A542 = 6.7706e3
C_A542 = 2.3671818e8
n_oil_extended_A542 = OF.cauchy(wavelengths_extrapolated, A_A542, B_A542, C_A542)

n_DG = OF.KK(wavelengths*1e-9, n_I_DG_mean)
n_DB = OF.KK(wavelengths*1e-9, n_I_DB_mean)
n_T = OF.KK(wavelengths*1e-9, n_I_T_mean)
n_Y = OF.KK(wavelengths*1e-9, n_I_Y_mean)
# KK on extrapolated and Lorentz fitted n_i
n_DG_extra = OF.KK(wavelengths_extrapolated*1e-9, n_I_DG_fit)
n_DG_extra_mStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_DG_fit_mStd)
n_DG_extra_pStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_DG_fit_pStd)
n_DG_extra_avg = n_DG_extra
n_DG_extra_std = sensitivity_uncertainty(
    n_DG_extra, n_DG_extra_mStd, n_DG_extra_pStd
)

n_DB_extra = OF.KK(wavelengths_extrapolated*1e-9, n_I_DB_fit)
n_DB_extra_mStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_DB_fit_mStd)
n_DB_extra_pStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_DB_fit_pStd)
n_DB_extra_avg = n_DB_extra
n_DB_extra_std = sensitivity_uncertainty(
    n_DB_extra, n_DB_extra_mStd, n_DB_extra_pStd
)

n_T_extra = OF.KK(wavelengths_extrapolated*1e-9, n_I_T_fit)
n_T_extra_mStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_T_fit_mStd)
n_T_extra_pStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_T_fit_pStd)
n_T_extra_avg = n_T_extra
n_T_extra_std = sensitivity_uncertainty(
    n_T_extra, n_T_extra_mStd, n_T_extra_pStd
)

n_Y_extra = OF.KK(wavelengths_extrapolated*1e-9, n_I_Y_fit)
n_Y_extra_mStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_Y_fit_mStd)
n_Y_extra_pStd = OF.KK(wavelengths_extrapolated*1e-9, n_I_Y_fit_pStd)
n_Y_extra_avg = n_Y_extra
n_Y_extra_std = sensitivity_uncertainty(
    n_Y_extra, n_Y_extra_mStd, n_Y_extra_pStd
)

# KK plus chitin
n_DG_extra_chitin = n_DG_extra-1+n_chitin_extended
n_DG_extra_avg_chitin = n_DG_extra_avg-1+n_chitin_extended
n_DB_extra_chitin = n_DB_extra-1+n_chitin_extended
n_DB_extra_avg_chitin = n_DB_extra_avg-1+n_chitin_extended
n_T_extra_chitin = n_T_extra-1+n_chitin_extended
n_T_extra_avg_chitin = n_T_extra_avg-1+n_chitin_extended
n_Y_extra_chitin = n_Y_extra-1+n_chitin_extended
n_Y_extra_avg_chitin = n_Y_extra_avg-1+n_chitin_extended

# ! fit n with chitin

fig, ax1 = plt.subplots()
linewidth = 3
# Extrapolated n based on Lorentz fit
ax1.plot(wavelengths_extrapolated, n_DG_extra, label = 'DG_KK_ex', color = color_DG, linestyle='-', linewidth=linewidth)
ax1.plot(wavelengths_extrapolated, n_DB_extra, label = 'DB_KK_ex', color = color_DB, linestyle='-', linewidth=linewidth)
ax1.plot(wavelengths_extrapolated, n_T_extra, label = 'T_KK_ex', color = color_T, linestyle='-', linewidth=linewidth)
ax1.plot(wavelengths_extrapolated, n_Y_extra, label = 'Y_KK_ex', color = color_Y, linestyle='-', linewidth=linewidth)

ax1.set_xlabel('Wavelength [nm]')
ax1.set_ylabel(r'$\Re$(n)', color='black')
ax1.set_xlim(wavelengths_extrapolated[0],wavelengths_extrapolated[-1])
ax1.tick_params('y', colors='black')

# Create a twin Axes for n_i
ax2 = ax1.twinx()

ax2.plot(wavelengths_extrapolated, n_I_DG_fit, label = 'Lorentzian fit', color = color_DG, linestyle=':', linewidth=linewidth)
ax2.plot(wavelengths_extrapolated, n_I_DB_fit, label = 'Lorentzian fit', color = color_DB, linestyle=':', linewidth=linewidth)
ax2.plot(wavelengths_extrapolated, n_I_T_fit, label = 'Lorentzian fit', color = color_T, linestyle=':', linewidth=linewidth)
ax2.plot(wavelengths_extrapolated, n_I_Y_fit, label = 'Lorentzian fit', color = color_Y, linestyle=':', linewidth=linewidth)
ax2.set_ylabel(r'$\Im$(n)', color='black')
ax2.tick_params('y', colors='black')

# Add legend
# ax1.legend(loc='upper left')
# ax2.legend(loc='lower right')

# Set the title
plt.title("Kramers Kronig")
plt.savefig('KramersKronig_nk.png', dpi=300, bbox_inches='tight')
plt.show()

# Plot refractive indices
fig, ax1 = plt.subplots()
linewidth = 2
# ax1.plot(wavelengths, n_DG, label = 'DG_KK', color = color_DG)
# ax1.plot(wavelengths, n_DB, label = 'DB_KK', color = color_DB)
# ax1.plot(wavelengths, n_T, label = 'T_KK', color = color_T)
# ax1.plot(wavelengths, n_Y, label = 'Y_KK', color = color_Y)
# Extrapolated n based on Lorentz fit
# ax1.plot(wavelengths_extrapolated, n_DG_extra, label = 'DG_KK_ex', color = color_DG, linestyle=':')
# ax1.plot(wavelengths_extrapolated, n_DB_extra, label = 'DB_KK_ex', color = color_DB, linestyle=':')
# ax1.plot(wavelengths_extrapolated, n_T_extra, label = 'T_KK_ex', color = color_T, linestyle=':')
# ax1.plot(wavelengths_extrapolated, n_Y_extra, label = 'Y_KK_ex', color = color_Y, linestyle=':')
# ! Plot chitin refractive index
ax1.plot(wavelengths_extrapolated, n_chitin_extended, label = 'Chitin', color = 'black', linestyle='-', linewidth=linewidth)
# Corrected n
# ax1.plot(wavelengths_extrapolated, n_DG_extra_chitin, label = 'DG', color = color_DG, linestyle='-', linewidth=linewidth)
# ax1.plot(wavelengths_extrapolated, n_DB_extra_chitin, label = 'DB', color = color_DB, linestyle='-', linewidth=linewidth)
# ax1.plot(wavelengths_extrapolated, n_T_extra_chitin, label = 'T', color = color_T, linestyle='-', linewidth=linewidth)
# ax1.plot(wavelengths_extrapolated, n_Y_extra_chitin, label = 'Y', color = color_Y, linestyle='-', linewidth=linewidth)
# with errorbars
linestyle = '-'
alpha = 0.2
# ax1.errorbar(wavelengths_extrapolated, n_DG_extra_avg_chitin, yerr=n_DG_extra_std, fmt=linestyle, label = 'B', errorevery=15, color = color_DG, capsize=5)
# ax1.errorbar(wavelengths_extrapolated, n_DB_extra_avg_chitin, yerr=n_DB_extra_std, fmt=linestyle, label = 'O', errorevery=15, color = color_DB, capsize=5)
# ax1.errorbar(wavelengths_extrapolated, n_T_extra_avg_chitin, yerr=n_T_extra_std, fmt=linestyle, label = 'G', errorevery=15, color = color_T, capsize=5)
# ax1.errorbar(wavelengths_extrapolated, n_Y_extra_avg_chitin, yerr=n_Y_extra_std, fmt=linestyle, label = 'Y', errorevery=15, color = color_Y, capsize=5)
ax1.fill_between(wavelengths_extrapolated, n_DG_extra_avg_chitin - n_DG_extra_std, n_DG_extra_avg_chitin + n_DG_extra_std, color=color_DG, alpha=alpha)
ax1.plot(wavelengths_extrapolated, n_DG_extra_avg_chitin, label='B', color=color_DG, linestyle=linestyle, linewidth=linewidth)

ax1.plot(wavelengths_extrapolated, n_DB_extra_avg_chitin, label='O', color=color_DB, linestyle=linestyle, linewidth=linewidth)
ax1.fill_between(wavelengths_extrapolated, n_DB_extra_avg_chitin - n_DB_extra_std, n_DB_extra_avg_chitin + n_DB_extra_std, color=color_DB, alpha=alpha)

ax1.plot(wavelengths_extrapolated, n_T_extra_avg_chitin, label='G', color=color_T, linestyle=linestyle, linewidth=linewidth)
ax1.fill_between(wavelengths_extrapolated, n_T_extra_avg_chitin - n_T_extra_std, n_T_extra_avg_chitin + n_T_extra_std, color=color_T, alpha=alpha)

ax1.plot(wavelengths_extrapolated, n_Y_extra_avg_chitin, label='Y', color=color_Y, linestyle=linestyle, linewidth=linewidth)
ax1.fill_between(wavelengths_extrapolated, n_Y_extra_avg_chitin - n_Y_extra_std, n_Y_extra_avg_chitin + n_Y_extra_std, color=color_Y, alpha=alpha)
# Index matching oil
ax1.plot(wavelengths_extrapolated, n_oil_extended, label = 'Oil', color = 'grey', linestyle='--', linewidth=linewidth)
# ax1.plot(wavelengths_extrapolated, n_oil_extended_A542, label = 'OilA1.542', color = 'red', linestyle='--', linewidth=1.5)


ax1.set_xlabel('Wavelength [nm]')
ax1.set_ylabel(r'$\Re$(n)', color='black')
ax1.set_ylim(1.53, 1.62)
# ax1.set_xlim(wavelengths_extrapolated[0],wavelengths_extrapolated[-1])
ax1.set_xlim(300,800)
ax1.tick_params('y', colors='black')

# Create a twin Axes for n_i
# ax2 = ax1.twinx()

# ax2.plot(wavelengths, n_I_DG_mean, label = 'DG', color = color_DG, linestyle=':')
# ax2.plot(wavelengths, n_I_DB_mean, label = 'DB', color = color_DB, linestyle=':')
# ax2.plot(wavelengths, n_I_T_mean, label = 'T', color = color_T, linestyle=':')
# ax2.plot(wavelengths, n_I_Y_mean, label = 'Y', color = color_Y, linestyle=':')
# ax2.set_ylabel('n_imaginary', color='red')
# ax2.tick_params('y', colors='red')


# Add legend
# ax1.legend(loc='upper left', ncol=1, bbox_to_anchor=(1, 1))
ax1.legend(loc='upper right', ncol=1)
# ax2.legend(loc='upper right')

# Set the title
# plt.title("Pigment Kramers-Kronig combined with chitin")

plt.savefig('Chitin_Pigment_KK_2.png', dpi=300, bbox_inches='tight', pad_inches=0.1, transparent=True)
plt.show()
# %%
# # 5a) Save data to CSV file

# # Create a list of data rows
# data = []
# for i in range(len(wavelengths_extrapolated)):
#     row = [wavelengths_extrapolated[i], n_DG_extra_avg_chitin[i], n_DB_extra_avg_chitin[i], n_T_extra_avg_chitin[i], n_Y_extra_avg_chitin[i]]
#     data.append(row)

# # Define the column names
# columns = ['Wavelength [nm]', 'Dark Green', 'Dark Brown', 'Turquoise', 'Yellow']

# # Write the data to a CSV file
# filename = 'RefractiveIndices_Scales.csv'
# with open(filename, 'w', newline='') as file:
#     writer = csv.writer(file)
#     writer.writerow(columns)
#     writer.writerows(data)

# print(f"Data saved to {filename}")
# %%
# 5b) Save refractive-index data to text files
def validate_output_arrays(sample_name, *arrays):
    """Validate one-dimensional, equal-length, finite output columns."""
    arrays = [np.asarray(array, dtype=float) for array in arrays]
    shapes = [array.shape for array in arrays]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError(f"{sample_name}: expected 1D arrays, got {shapes}")
    lengths = [array.size for array in arrays]
    if len(set(lengths)) != 1:
        raise ValueError(f"{sample_name}: output lengths do not match: {lengths}")
    for column_index, array in enumerate(arrays):
        if not np.all(np.isfinite(array)):
            count = int(np.count_nonzero(~np.isfinite(array)))
            raise ValueError(
                f"{sample_name}: column {column_index} contains "
                f"{count} nonfinite values"
            )
    return arrays


def save_refractive_index_txt(filename, sample_name, wavelengths_nm,
                              n_real, n_imag, n_real_std, n_imag_std):
    arrays = validate_output_arrays(
        sample_name, wavelengths_nm, n_real, n_imag, n_real_std, n_imag_std
    )
    output = np.column_stack(arrays)
    header = "Wavelength [nm]\tn_real\tn_imag\tn_real_std\tn_imag_std"
    np.savetxt(
        filename, output, delimiter="\t", header=header,
        comments="", fmt="%.10e"
    )
    print(f"Saved {sample_name}: {filename} with shape {output.shape}")


save_refractive_index_txt(
    'RI_DG_extended.txt', 'DG', wavelengths_extrapolated,
    n_DG_extra_avg_chitin, n_I_DG_fit, 
    n_DG_extra_std, n_I_DG_std_extrapolated
)
save_refractive_index_txt(
    'RI_DB_extended.txt', 'DB', wavelengths_extrapolated,
    n_DB_extra_avg_chitin, n_I_DB_fit,
    n_DB_extra_std, n_I_DB_std_extrapolated
)
save_refractive_index_txt(
    'RI_T_extended.txt', 'T', wavelengths_extrapolated,
    n_T_extra_avg_chitin, n_I_T_fit,
    n_T_extra_std, n_I_T_std_extrapolated
)
save_refractive_index_txt(
    'RI_Y_extended.txt', 'Y', wavelengths_extrapolated,
    n_Y_extra_avg_chitin, n_I_Y_fit,
    n_Y_extra_std, n_I_Y_std_extrapolated
)
