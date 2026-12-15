# -*- coding: utf-8 -*-
"""
Created on Mon Jul 10 16:39:12 2023

@author: Bauernfe
"""

# -*- coding: utf-8 -*-
"""
Script to systematically read in, average and output spectra
"""

import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.pyplot as mpl
from scipy.signal import savgol_filter, general_gaussian
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import  matplotlib.font_manager
from timeit import default_timer as timer
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from lmfit.models import PseudoVoigtModel, ConstantModel, PowerLawModel, GaussianModel,LinearModel

start = timer()
#plot configuration settings
plt.close("all")
SMALL_SIZE = 23
MEDIUM_SIZE = 28
BIGGER_SIZE = 22
plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=MEDIUM_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=MEDIUM_SIZE)  # fontsize of the figure title

plt.rcParams["font.family"] = "Arial"
plt.rcParams['xtick.major.pad']='8' #distance of values to the x axis
plt.rcParams['ytick.major.pad']='8' #distance of values to the y axis


mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


'''
read in the data from the output file of oceanview, leave out header and jump right to the data columns, which are read to the arrays xaxis, yaxis; 
These two arrays are stacked together to form a (2,length of dataset) array, which is returned.
'''
def read_spectrum_output(directorypath, filename):
    with open(directorypath+"/"+filename, "r") as file:
        lines = file.read().splitlines()
        headlinecount=0
        header=""
        xaxis=[]
        yaxis=[]
        hit_headerend=False
        for line in lines: 
            if hit_headerend==False:
                headlinecount+=1
                header=header+line+"\n"                  
                if "Begin Spectral Data" in line:
                    hit_headerend=True
            else: 
                xaxis.append(float(line.split()[0]))
                yaxis.append(float(line.split()[1]))
                data=np.column_stack((xaxis, yaxis))
    return data

'''
check if all entries in the list are equal
'''
def all_equal_ivo(lst):
    return not lst or lst.count(lst[0]) == len(lst)        

'''
average the respective datasets; The length of the datasets related to the different repetitions of the measurement is checked, to make sure the are of equal length. Program exits if there is a problem. 
If the datasets have the same length, equal data point spacing and equal xaxis sections are assumed. The data arrays (yaxis) are summed element wise and divided by the number of repetitions ("number_of_measurements") performed, to obtain the average.
'''
def average_repetitions_variable(dict_of_repetitions):
    #number_of_measurements=len(dict_of_repetitions)
    #make sure the data have the same length and equal sampling points
    lengthofdatasets=[]
    for item in dict_of_repetitions:
       lengthofdatasets.append(len(dict_of_repetitions[item]))
       if not all_equal_ivo((lengthofdatasets)):
          sys.exit("Data have different length! Interrupted averaging process.")   
   #calculate the average
   # average=[sum(dict_of_repetitions[item][i,1]/number_of_measurements for item in dict_of_repetitions) for i in range(lengthofdatasets[0])]
    average=[]
    stddeviation=[]   
    for i in range(lengthofdatasets[0]):
        combined_measurement_points=np.column_stack([dict_of_repetitions[item][i,1] for item in dict_of_repetitions])
        average.append(np.average(combined_measurement_points))
        stddeviation.append(np.std(combined_measurement_points))
    return average, np.asarray(stddeviation)


 
"DARKGREEN"  
reflection={}
measurement_points=[]
results={}
    
directory="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/20230706_Svariabilis/20230706_Svariabilis_darkgreen"

#read in all necessary data and count how many repetitions of the same datapoint were measured
reflection_measurements=0

#read in the data from the data files
for filename in os.listdir(directory):
    if not filename.endswith(".txt"): continue
    if "elytra" in filename: continue
    if "carbontape" in filename: continue

    if "Reflection" in filename:
        print(filename)
        spectra_type="Reflection"
        reflection_measurements+=1
        reflection[filename]=read_spectrum_output(directory, filename)  
        stripped_filename = filename.split("_"+spectra_type)[0] #stripped filename is filename without the measurement type, here e.g. Reflection
        point="".join([stripped_filename.split("_")[-2],"_",stripped_filename.split("_")[-1]]) #point of interest on the sample, numbered accordingly in overview of sample
        if not point in measurement_points:
            measurement_points.append(point)
   
''' signal processing parameters fixed for all analysis runs '''
width = 1 #must be an odd number
polyorder = 0

#peak detection parameters
minimum_height=10
prominence=4

'''
calculate results in the form of averaged and slightly smoothed signals, with the structure of the stacked results array
result_array_stack = smoothed_averaged_data, smoothed_upper_error (the averaged data plus the standard deviation), smoothed_lower_error (the averaged data minus the standard deviation)
'''

plt.figure(num=1,figsize=(11,6.5), dpi=400)

peak_positions=[]

for point in measurement_points:
         
    print("Working on measurement point ", point)         
    #reflection spectrum
    if not reflection=={}:     
        
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        
        if "100x" in point:
            reflection_color="darkgreen"
            scale_color="darkgreen"
        else: continue
                       
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        print("Selected entries for the reflectance data \n",selectedentries)
        
        selected_reflection=dict((k, reflection[k]) for k in selectedentries if k in reflection)
        i=0
        spectra_type="Reflection"
        for entry in selectedentries:       
            stripped_filename = entry.split("_"+spectra_type)[0]
            #print(stripped_filename)
            #print(selected_reflection[entry][:,0],selected_reflection[entry][:,1])
            #plt.plot(selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100, color="grey", alpha=0.2, label=str(i)) #color="grey",alpha=0.3,
            peaks, _ = find_peaks(selected_reflection[entry][:,1], height=minimum_height,prominence=prominence)
            for peak in peaks:
                if (selected_reflection[entry][peak,0]<=600) and (selected_reflection[entry][peak,0]>=400):
                    print("Peak_single in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")
                    peak_positions.append(selected_reflection[entry][peak,0])
                i+=1
            
            #save the raw data for the output file
            if entry == selectedentries[0]:
                builddataout=np.column_stack((selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100))
            else:
                builddataout=np.column_stack((builddataout,selected_reflection[entry][:,1]/100))
        
        averaged_data_reflectance, standard_deviation_reflectance=average_repetitions_variable(selected_reflection)  
        
        #smooth the curve
        smoothed_averaged_data = savgol_filter(averaged_data_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_upper_error = savgol_filter(averaged_data_reflectance + standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_lower_error = savgol_filter(averaged_data_reflectance - standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)    
        print("maximum reflectance green ", max(smoothed_averaged_data[200:1000]))
        
        #detect peaks
        peaks, _ = find_peaks(smoothed_averaged_data, height=minimum_height,prominence=prominence)
        for peak in peaks:
            if (selected_reflection[entry][peak,0]<=950) and (selected_reflection[entry][peak,0]>=355):
                print("Peak in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")

        curve_darkgreen=plt.plot(selected_reflection[entry][:,0],smoothed_averaged_data/100, color=reflection_color, label=scale_color, lw=2)
        curve_darkgreen_fill=plt.fill_between(selected_reflection[entry][:,0], smoothed_lower_error/100,smoothed_upper_error/100,color=reflection_color, alpha=0.2)
            
        results["reflectance_"+stripped_filename]= np.stack((selected_reflection[entry][:,0],smoothed_averaged_data/100, smoothed_upper_error/100, smoothed_lower_error/100))     
 
# =============================================================================
# #fit with const + Gaussian distribution function
# const= ConstantModel(prefix="C_")
# params=const.make_params()
# params['C_c'].set(value=0.4 )
# 
# Gaussian= GaussianModel(prefix='G_') 
# params.update(Gaussian.make_params())
# params['G_center'].set(value=516, vary=True)
# params['G_amplitude'].set(value=1, min=0)
# params['G_sigma'].set(value=1)
# 
# model = Gaussian + const
# x=selected_reflection[entry][:,0][200:1000]
# y=smoothed_averaged_data[200:1000]/100
# init = model.eval(params, x=x)
# out = model.fit(y, params, x=x)
# comps = out.eval_components(x=x)
# 
# fit_green=plt.plot(x[:], out.best_fit, ':', label='Gaussian fit', color="grey", linewidth=2) 
# 
# #PV1 result
# center_green=out.params['G_center'].value
# fwhm_green=out.params['G_fwhm'].value
# sigma_green=out.params['G_sigma'].value
# print("Gaussian fit result")
# print("G center, FWHM, sigma : ", np.round([center_green, fwhm_green, sigma_green],2))    
# print("Constant at ", out.params['C_c'].value)
# =============================================================================
    

"TURQUOISE"  
reflection={}
measurement_points=[]
results={}
    
directory="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/20230706_Svariabilis/20230706_Svariabilis_turquoise"

#read in all necessary data and count how many repetitions of the same datapoint were measured
reflection_measurements=0

#read in the data from the data files
for filename in os.listdir(directory):
    if not filename.endswith(".txt"): continue
    if "elytra" in filename: continue
    if "carbontape" in filename: continue

    if "Reflection" in filename:
        print(filename)
        spectra_type="Reflection"
        reflection_measurements+=1
        reflection[filename]=read_spectrum_output(directory, filename)  
        stripped_filename = filename.split("_"+spectra_type)[0] #stripped filename is filename without the measurement type, here e.g. Reflection
        point="".join([stripped_filename.split("_")[-2],"_",stripped_filename.split("_")[-1]]) #point of interest on the sample, numbered accordingly in overview of sample
        if not point in measurement_points:
            measurement_points.append(point)
   

peak_positions=[]

for point in measurement_points:
         
    print("Working on measurement point ", point)         
    #reflection spectrum
    if not reflection=={}:     
        
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        
        if "100x" in point:
            reflection_color="turquoise"
            scale_color="turquoise"
        else: continue
                       
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        print("Selected entries for the reflectance data \n",selectedentries)
        
        selected_reflection=dict((k, reflection[k]) for k in selectedentries if k in reflection)
        i=0
        spectra_type="Reflection"
        for entry in selectedentries:       
            stripped_filename = entry.split("_"+spectra_type)[0]
            #print(stripped_filename)
            #print(selected_reflection[entry][:,0],selected_reflection[entry][:,1])
            #plt.plot(selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100, color="grey", alpha=0.2, label=str(i)) #color="grey",alpha=0.3,
            peaks, _ = find_peaks(selected_reflection[entry][:,1], height=minimum_height,prominence=prominence)
            for peak in peaks:
                if (selected_reflection[entry][peak,0]<=600) and (selected_reflection[entry][peak,0]>=400):
                    print("Peak_single in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")
                    peak_positions.append(selected_reflection[entry][peak,0])
                i+=1
            
            #save the raw data for the output file
            if entry == selectedentries[0]:
                builddataout=np.column_stack((selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100))
            else:
                builddataout=np.column_stack((builddataout,selected_reflection[entry][:,1]/100))
        
        averaged_data_reflectance, standard_deviation_reflectance=average_repetitions_variable(selected_reflection)  
        
        #smooth the curve
        smoothed_averaged_data = savgol_filter(averaged_data_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_upper_error = savgol_filter(averaged_data_reflectance + standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_lower_error = savgol_filter(averaged_data_reflectance - standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)    
        print("maximum reflectance green ", max(smoothed_averaged_data[200:1000]))
        
        #detect peaks
        peaks, _ = find_peaks(smoothed_averaged_data, height=minimum_height,prominence=prominence)
        for peak in peaks:
            if (selected_reflection[entry][peak,0]<=950) and (selected_reflection[entry][peak,0]>=355):
                print("Peak in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")

        curve_turquoise=plt.plot(selected_reflection[entry][:,0],smoothed_averaged_data/100, color=reflection_color, label=scale_color, lw=2)
        curve_turquoise_fill=plt.fill_between(selected_reflection[entry][:,0], smoothed_lower_error/100,smoothed_upper_error/100,color=reflection_color, alpha=0.2)
            
        results["reflectance_"+stripped_filename]= np.stack((selected_reflection[entry][:,0],smoothed_averaged_data/100, smoothed_upper_error/100, smoothed_lower_error/100))     



"ORANGE"  
reflection={}
measurement_points=[]
results={}
    
directory="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/20230706_Svariabilis/20230706_Svariabilis_orange"

#read in all necessary data and count how many repetitions of the same datapoint were measured
reflection_measurements=0

#read in the data from the data files
for filename in os.listdir(directory):
    if not filename.endswith(".txt"): continue
    if "elytra" in filename: continue
    if "carbontape" in filename: continue

    if "Reflection" in filename:
        print(filename)
        spectra_type="Reflection"
        reflection_measurements+=1
        reflection[filename]=read_spectrum_output(directory, filename)  
        stripped_filename = filename.split("_"+spectra_type)[0] #stripped filename is filename without the measurement type, here e.g. Reflection
        point="".join([stripped_filename.split("_")[-2],"_",stripped_filename.split("_")[-1]]) #point of interest on the sample, numbered accordingly in overview of sample
        if not point in measurement_points:
            measurement_points.append(point)
   

peak_positions=[]

for point in measurement_points:
         
    print("Working on measurement point ", point)         
    #reflection spectrum
    if not reflection=={}:     
        
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        
        if "100x" in point:
            reflection_color="chocolate"
            scale_color="chocolate"
        else: continue
                       
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        print("Selected entries for the reflectance data \n",selectedentries)
        
        selected_reflection=dict((k, reflection[k]) for k in selectedentries if k in reflection)
        i=0
        spectra_type="Reflection"
        for entry in selectedentries:       
            stripped_filename = entry.split("_"+spectra_type)[0]
            #print(stripped_filename)
            #print(selected_reflection[entry][:,0],selected_reflection[entry][:,1])
            #plt.plot(selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100, color="grey", alpha=0.2, label=str(i)) #color="grey",alpha=0.3,
            peaks, _ = find_peaks(selected_reflection[entry][:,1], height=minimum_height,prominence=prominence)
            for peak in peaks:
                if (selected_reflection[entry][peak,0]<=600) and (selected_reflection[entry][peak,0]>=400):
                    print("Peak_single in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")
                    peak_positions.append(selected_reflection[entry][peak,0])
                i+=1
            
            #save the raw data for the output file
            if entry == selectedentries[0]:
                builddataout=np.column_stack((selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100))
            else:
                builddataout=np.column_stack((builddataout,selected_reflection[entry][:,1]/100))
        
        averaged_data_reflectance, standard_deviation_reflectance=average_repetitions_variable(selected_reflection)  
        
        #smooth the curve
        smoothed_averaged_data = savgol_filter(averaged_data_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_upper_error = savgol_filter(averaged_data_reflectance + standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_lower_error = savgol_filter(averaged_data_reflectance - standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)    
        print("maximum reflectance green ", max(smoothed_averaged_data[200:1000]))
        
        #detect peaks
        peaks, _ = find_peaks(smoothed_averaged_data, height=minimum_height,prominence=prominence)
        for peak in peaks:
            if (selected_reflection[entry][peak,0]<=950) and (selected_reflection[entry][peak,0]>=355):
                print("Peak in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")

        curve_orange=plt.plot(selected_reflection[entry][:,0],smoothed_averaged_data/100, color=reflection_color, label=scale_color, lw=2)
        curve_orange_fill=plt.fill_between(selected_reflection[entry][:,0], smoothed_lower_error/100,smoothed_upper_error/100,color=reflection_color, alpha=0.2)
            
        results["reflectance_"+stripped_filename]= np.stack((selected_reflection[entry][:,0],smoothed_averaged_data/100, smoothed_upper_error/100, smoothed_lower_error/100))     



"YELLOW"  
reflection={}
measurement_points=[]
results={}
    
directory="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/20230706_Svariabilis/20230706_Svariabilis_yellow"

#read in all necessary data and count how many repetitions of the same datapoint were measured
reflection_measurements=0

#read in the data from the data files
for filename in os.listdir(directory):
    if not filename.endswith(".txt"): continue
    if "elytra" in filename: continue
    if "carbontape" in filename: continue

    if "Reflection" in filename:
        print(filename)
        spectra_type="Reflection"
        reflection_measurements+=1
        reflection[filename]=read_spectrum_output(directory, filename)  
        stripped_filename = filename.split("_"+spectra_type)[0] #stripped filename is filename without the measurement type, here e.g. Reflection
        point="".join([stripped_filename.split("_")[-2],"_",stripped_filename.split("_")[-1]]) #point of interest on the sample, numbered accordingly in overview of sample
        if not point in measurement_points:
            measurement_points.append(point)
   

peak_positions=[]

for point in measurement_points:
         
    print("Working on measurement point ", point)         
    #reflection spectrum
    if not reflection=={}:     
        
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        
        if "100x" in point:
            reflection_color="gold"
            scale_color="gold"
        else: continue
                       
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        print("Selected entries for the reflectance data \n",selectedentries)
        
        selected_reflection=dict((k, reflection[k]) for k in selectedentries if k in reflection)
        i=0
        spectra_type="Reflection"
        for entry in selectedentries:       
            stripped_filename = entry.split("_"+spectra_type)[0]
            #print(stripped_filename)
            #print(selected_reflection[entry][:,0],selected_reflection[entry][:,1])
            #plt.plot(selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100, color="grey", alpha=0.2, label=str(i)) #color="grey",alpha=0.3,
            peaks, _ = find_peaks(selected_reflection[entry][:,1], height=minimum_height,prominence=prominence)
            for peak in peaks:
                if (selected_reflection[entry][peak,0]<=600) and (selected_reflection[entry][peak,0]>=400):
                    print("Peak_single in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")
                    peak_positions.append(selected_reflection[entry][peak,0])
                i+=1
            
            #save the raw data for the output file
            if entry == selectedentries[0]:
                builddataout=np.column_stack((selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100))
            else:
                builddataout=np.column_stack((builddataout,selected_reflection[entry][:,1]/100))
        
        averaged_data_reflectance, standard_deviation_reflectance=average_repetitions_variable(selected_reflection)  
        
        #smooth the curve
        smoothed_averaged_data = savgol_filter(averaged_data_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_upper_error = savgol_filter(averaged_data_reflectance + standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_lower_error = savgol_filter(averaged_data_reflectance - standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)    
        print("maximum reflectance green ", max(smoothed_averaged_data[200:1000]))
        
        #detect peaks
        peaks, _ = find_peaks(smoothed_averaged_data, height=minimum_height,prominence=prominence)
        for peak in peaks:
            if (selected_reflection[entry][peak,0]<=950) and (selected_reflection[entry][peak,0]>=355):
                print("Peak in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")

        curve_yellow=plt.plot(selected_reflection[entry][:,0],smoothed_averaged_data/100, color=reflection_color, label=scale_color, lw=2)
        curve_yellow_fill=plt.fill_between(selected_reflection[entry][:,0], smoothed_lower_error/100,smoothed_upper_error/100,color=reflection_color, alpha=0.2)
            
        results["reflectance_"+stripped_filename]= np.stack((selected_reflection[entry][:,0],smoothed_averaged_data/100, smoothed_upper_error/100, smoothed_lower_error/100))     


"ELYTRA"  
reflection={}
measurement_points=[]
results={}
    
directory="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/20230706_Svariabilis/20230706_Svariabilis_elytra"

#read in all necessary data and count how many repetitions of the same datapoint were measured
reflection_measurements=0

#read in the data from the data files
for filename in os.listdir(directory):
    if not filename.endswith(".txt"): continue

    if "Reflection" in filename:
        print(filename)
        spectra_type="Reflection"
        reflection_measurements+=1
        reflection[filename]=read_spectrum_output(directory, filename)  
        stripped_filename = filename.split("_"+spectra_type)[0] #stripped filename is filename without the measurement type, here e.g. Reflection
        point="".join([stripped_filename.split("_")[-2],"_",stripped_filename.split("_")[-1]]) #point of interest on the sample, numbered accordingly in overview of sample
        if not point in measurement_points:
            measurement_points.append(point)
   

peak_positions=[]

for point in measurement_points:
         
    print("Working on measurement point ", point)         
    #reflection spectrum
    if not reflection=={}:     
        
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        
        if "100x" in point:
            reflection_color="k"
            scale_color="k"
        else: continue
                       
        selectedentries=[key for key, value in reflection.items() if point in key.lower()]
        print("Selected entries for the reflectance data \n",selectedentries)
        
        selected_reflection=dict((k, reflection[k]) for k in selectedentries if k in reflection)
        i=0
        spectra_type="Reflection"
        for entry in selectedentries:       
            stripped_filename = entry.split("_"+spectra_type)[0]
            #print(stripped_filename)
            #print(selected_reflection[entry][:,0],selected_reflection[entry][:,1])
            #plt.plot(selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100, color="grey", alpha=0.2, label=str(i)) #color="grey",alpha=0.3,
            peaks, _ = find_peaks(selected_reflection[entry][:,1], height=minimum_height,prominence=prominence)
            for peak in peaks:
                if (selected_reflection[entry][peak,0]<=600) and (selected_reflection[entry][peak,0]>=400):
                    print("Peak_single in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")
                    peak_positions.append(selected_reflection[entry][peak,0])
                i+=1
            
            #save the raw data for the output file
            if entry == selectedentries[0]:
                builddataout=np.column_stack((selected_reflection[entry][:,0],selected_reflection[entry][:,1]/100))
            else:
                builddataout=np.column_stack((builddataout,selected_reflection[entry][:,1]/100))
        
        averaged_data_reflectance, standard_deviation_reflectance=average_repetitions_variable(selected_reflection)  
        
        #smooth the curve
        smoothed_averaged_data = savgol_filter(averaged_data_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_upper_error = savgol_filter(averaged_data_reflectance + standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)
        smoothed_lower_error = savgol_filter(averaged_data_reflectance - standard_deviation_reflectance, width, polyorder = polyorder, deriv=0)    
        print("maximum reflectance green ", max(smoothed_averaged_data[200:1000]))
        
        #detect peaks
        peaks, _ = find_peaks(smoothed_averaged_data, height=minimum_height,prominence=prominence)
        for peak in peaks:
            if (selected_reflection[entry][peak,0]<=950) and (selected_reflection[entry][peak,0]>=355):
                print("Peak in reflectance for "+stripped_filename+" at ", selected_reflection[entry][peak,0], "nm")

        curve_elytra=plt.plot(selected_reflection[entry][:,0],smoothed_averaged_data/100, color=reflection_color, label=scale_color, lw=2)
        curve_elytra_fill=plt.fill_between(selected_reflection[entry][:,0], smoothed_lower_error/100,smoothed_upper_error/100,color=reflection_color, alpha=0.2)
            
        results["reflectance_"+stripped_filename]= np.stack((selected_reflection[entry][:,0],smoothed_averaged_data/100, smoothed_upper_error/100, smoothed_lower_error/100))     







#peakline_green=plt.axvline(x = center_green, color = 'grey',linestyle=":", alpha=0.3, lw=2) 
plt.figure(num=1,figsize=(6.4,6), dpi=400)
plt.xlim(400,800)  
plt.ylim(0,1.5)        
plt.xlabel("wavelength [nm]")
plt.ylabel("reflectance")
plt.legend(handles=[(curve_darkgreen[0], curve_darkgreen_fill),
                    (curve_turquoise[0], curve_turquoise_fill),
                    (curve_orange[0], curve_orange_fill),
                    (curve_yellow[0], curve_yellow_fill),
                    (curve_elytra[0], curve_elytra_fill)],
                    labels=["darkgreen", "turquoise", "darkbrown","yellow", "elytra"], 
                    loc="upper left", ncol=2, columnspacing=0.5,facecolor=None, framealpha=0)  

                    
plt.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 


#fig.tight_layout()
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/LM_result"+'.pdf', dpi=400, transparent=True, bbox_inches='tight')
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/LM/LM_result"+'.png', dpi=400, transparent=True, bbox_inches='tight')
plt.show()
plt.close("all")

end = timer()
print("Duration of execution: ",round(end - start,2), "s") # Time in seconds
