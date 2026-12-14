# -*- coding: utf-8 -*-
"""
Created on Mon May  9 09:52:37 2022

@author: Bauernfe
"""

import numpy as np
import os
# import syss
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, general_gaussian
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import csv
import cv2

print("Set the correct voxel size")
voxelsize_cubelength=10 #nm

print("Pay attention to the values involved, the binary might be the wrong way round or the value not recognized.")

res_tuple = cv2.imreadmulti('C:/Users/SchwarzN/switchdrive/Institution/P3_S-Variabilis/3D_Binary/Yellow_110perc.tif', flags = cv2.IMREAD_UNCHANGED)

data=res_tuple[1]

yi= res_tuple[1][0].shape[0] #number of y values
xi= res_tuple[1][0].shape[1] #number of x values
zi=len(res_tuple[1]) #number of slices

slice_nr=0

print("Unique values in the data set: ", np.unique(data))

if np.array_equal(np.unique(data),[0, 1]):
    binary=True 
    print("Processing binary data")
    air=[0,0 ,0]
    # plt.imshow(res_tuple[1][slice_nr][:yi,:xi]*255, interpolation='nearest') #plot the first slice
else: 
    binary=False
    print("Processing RGB data")
    air=[255,255 ,255]
    # plt.imshow(res_tuple[1][slice_nr][:yi,:xi], interpolation='nearest') #plot the first slice


#%%%
with open('C:/Users/SchwarzN/switchdrive/Institution/P3_S-Variabilis/3D_Binary/Yellow_110perc.txt', 'w') as f: #write the values in the required format to a text file
    f.write(str(xi)+" "+str(0)+" "+str(xi*voxelsize_cubelength/1000)+"\n") #absolute size in um
    f.write(str(yi)+" "+str(0)+" "+str(yi*voxelsize_cubelength/1000)+"\n")
    f.write(str(zi)+" "+str(0)+" "+str(zi*voxelsize_cubelength/1000)+"\n")
    for z_index in range(0,zi):
        if z_index % 10==0:
            print("Slice "+str(z_index)+" is being written")
            
        for y_index in reversed(range(0,yi)):
            
            for x_index in range(0,xi):
                
                result=data[z_index][y_index,x_index]
                if not np.array_equal(result,air): result=1
                if np.array_equal(result,air): result=0
                #print("X value "+str(x_index), "Y value "+str(y_index), result, " is being written")
                
                
                f.write(str(result)+"\n")


               
