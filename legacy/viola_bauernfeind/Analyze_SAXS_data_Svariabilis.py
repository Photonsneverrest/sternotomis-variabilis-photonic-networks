# -*- coding: utf-8 -*-
"""
Created on Mon Sep 12 14:37:02 2022

@author: Bauernfe
"""

#import the needed modules
import numpy as np #general array handling and mathematical functions
import os #control ofoperating system, to access folders
import sys #system operation, program run control
import matplotlib.pyplot as plt #plotting
from scipy.signal import savgol_filter, general_gaussian #signal processing 
from scipy.signal import find_peaks, peak_prominences #peak identification 
import  matplotlib.font_manager #font manager
from timeit import default_timer as timer #runtime detection
import matplotlib as mpl #plotting library
import pandas as pd
from numpy import diff
import math
from lmfit.models import PseudoVoigtModel, ConstantModel, PowerLawModel, GaussianModel,LinearModel
import matplotlib.ticker as mticker
from itertools import combinations
import gemmi

cmap = mpl.cm.rainbow #rainbow colormap
start = timer() #start the runtime

#plot configuration
plt.close("all")
SMALL_SIZE = 25
MEDIUM_SIZE = 30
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



plt.close("all")

#fig=plt.figure (num=1,figsize=(14.4,6), dpi=400)  
fig=plt.figure (num=1,figsize=(10,15), dpi=400)  

""" Peak positions for fitting of different space groups"""
n=np.arange(0,30,1)
index_range=np.arange(-8,8,1)
h_range=index_range
k_range=index_range
l_range=index_range
max_relq_expected_peak=4

def convert_hkl_sum(h,k,l):
    return (h**2+k**2+l**2)

class SPACEGROUP(object):
    
    """Space group 71 Immm ========================================================================================"""
    def spacegroup_71(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l!=0:
                        result1=np.intersect1d(h+l,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))  
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l)) 
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))  
                            
                    if h==0 and k!=0 and l==0:
                        result=np.intersect1d(k,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Immm moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    """Space group 72 Ibam ========================================================================================"""
    def spacegroup_72(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                                           
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k,n_condition)
                        result2=np.intersect1d(l,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l!=0:
                        result1=np.intersect1d(h,n_condition)
                        result2=np.intersect1d(l,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))  
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l)) 
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))  
                            
                    if h==0 and k!=0 and l==0:
                        result=np.intersect1d(k,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                        
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Ibam moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    """Space group 87 I4/m ========================================================================================"""
    def spacegroup_87(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                                       
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4/m moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    
    """Space group 88 I4(1)a ========================================================================================"""
    def spacegroup_88(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h,n_condition)
                        result2=np.intersect1d(k,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                                       
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==-h and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4(1)a moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]

            
    
    
    """Space group 98 I4(1)22 ========================================================================================"""
    def spacegroup_98(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                                       
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))         
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4(1)22 moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
     
    """Space group 109 I4(1)md ========================================================================================"""
    def spacegroup_109(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                                       
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(2*h+l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))         
                   
                    if h!=0 and k==-h and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4(1)md moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
    
    
    """Space group 121 I-42m ========================================================================================"""
    def spacegroup_121(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))         
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I-42m moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
    
    
    """Space group 122 I-42d ========================================================================================"""
    def spacegroup_122(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(2*h+l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==-h and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I-42d moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    """Space group 140 I4/mcm ========================================================================================"""
    def spacegroup_140(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h+k,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k,n_condition)
                        result2=np.intersect1d(l,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4/mcm moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    """Space group 141 I4(1)/amd ========================================================================================"""
    def spacegroup_141(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h,n_condition)
                        result2=np.intersect1d(k,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(2*h+l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==-h and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4(1)/amd moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    
    """Space group 142 I4(1)/acd ========================================================================================"""
    def spacegroup_142(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l==0:
                        result1=np.intersect1d(h,n_condition)
                        result2=np.intersect1d(k,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))                        
                            
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k,n_condition)
                        result2=np.intersect1d(l,n_condition)
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))   
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(2*h+l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k==0 and l!=0:
                        result=np.intersect1d(l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==-h and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I4(1)/acd moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
    
    
    
    """Space group 220 I-43d ========================================================================================"""
    def spacegroup_220(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(2*h+l,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,2*n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                          
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("I-43d moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
            
    
    """Space group 221 Pm-3m ========================================================================================"""
    
    def spacegroup_221(h_range, k_range, l_range, cutoff_rel_qvalue):
        results=[]
        moduli=[]   
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    results.append([h,k,l])
                    moduli.append(convert_hkl_sum(h,k,l))
                    
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Pm-3m moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
    
    
    """Space group 225 Fm-3m ========================================================================================"""
    
    def spacegroup_225(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(h+l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                    
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k,n_condition)
                        result2=np.intersect1d(l,n_condition)
                        
                        if result1.size>0 and result2.size>0:
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k,n_condition)
                        result2=np.intersect1d(h+l,n_condition)
                        result3=np.intersect1d(k+l,n_condition)
                        if result1.size>0 and result2.size>0 and result3.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                    
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Fm-3m moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]
    
     
    """Space group 229 Im-3m ========================================================================================"""
    
    def spacegroup_229(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
            for k in k_range:
                for l in l_range:
                    if h!=0 and k==0 and l==0:
                        result=np.intersect1d(h,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k==h and l!=0:
                        result=np.intersect1d(l,n_condition)
                        if result.size>0:
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
                    
                    if h==0 and k!=0 and l!=0:
                        result1=np.intersect1d(k+l,n_condition)
                        if result1.size>0 :
                            results.append([h,k,l])   
                            moduli.append(convert_hkl_sum(h,k,l))
                            
                    if h!=0 and k!=0 and l!=0:
                        result1=np.intersect1d(h+k+l,n_condition)              
                        if result1.size>0 :
                            results.append([h,k,l])
                            moduli.append(convert_hkl_sum(h,k,l))
    
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Im-3m moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]                    
    
    
    """Space group 230 Ia-3d ========================================================================================"""
    
    def spacegroup_230(h_range, k_range, l_range, cutoff_rel_qvalue):
        n_condition=2*n
        results=[]
        moduli=[] 
        for h in h_range:
           for k in k_range:
               for l in l_range:
                   if h!=0 and k==0 and l==0:
                       result=np.intersect1d(h,2*n_condition)
                       if result.size>0:
                           results.append([h,k,l])
                           moduli.append(convert_hkl_sum(h,k,l))
                           
                   if h==0 and k!=0 and l!=0:
                       result1=np.intersect1d(k,n_condition)
                       result2=np.intersect1d(l,n_condition)
                       if result1.size>0 and result2.size>0:
                           results.append([h,k,l])   
                           moduli.append(convert_hkl_sum(h,k,l))
                           
                   if h!=0 and k==h and l!=0:
                       result=np.intersect1d(2*h+l,2*n_condition)
                       if result.size>0:
                           results.append([h,k,l])
                           moduli.append(convert_hkl_sum(h,k,l))
                           
                   if h!=0 and k!=0 and l!=0:
                       result1=np.intersect1d(h+k+l,n_condition)              
                       if result1.size>0 :
                           results.append([h,k,l])
                           moduli.append(convert_hkl_sum(h,k,l))
                           
        qmoduli= np.unique(moduli)     
        nonzero_indices=np.nonzero(qmoduli)  
        nonzero_qmoduli=qmoduli[nonzero_indices]
        nonzero_qmoduli_root_relative=np.sqrt(qmoduli[nonzero_indices])/np.sqrt(qmoduli[nonzero_indices])[0] 
        #print("Ia-3d moduli ",nonzero_qmoduli)
        return nonzero_qmoduli[nonzero_qmoduli_root_relative<cutoff_rel_qvalue],nonzero_qmoduli_root_relative[nonzero_qmoduli_root_relative<cutoff_rel_qvalue]            

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx,array[idx]
                
"""Plot all the peak positions and lines"""
all_qmoduli=[]
df_continuousq = pd.DataFrame() #prepare data to write in dataframe, continuous with binary values of 0,1
df_moduli_root = pd.DataFrame() #prepare data to write in dataframe, only moduli root values contained
df_moduli = pd.DataFrame() #prepare data to write in dataframe, only moduli root values contained
designed_relq=np.arange(0,max_relq_expected_peak,0.005555)
df_continuousq["desigend_relq"]=designed_relq

for f in [func for func in dir(SPACEGROUP) if callable(getattr(SPACEGROUP, func))]:
    if "spacegroup" in f:
        if not f.split("spacegroup_")[1] in ["221", "225", "229"]: continue
        print(f)
        method_name=f
        method = None
        try:
            method = getattr(SPACEGROUP, method_name)
            moduli, moduli_root=method(h_range, k_range, l_range,max_relq_expected_peak)  #moduli as h**2 + k**2+l**2  
            
            if len(moduli_root) > len(df_moduli_root):
                #print("hit it, maxindex", len(moduli_root)-1)
                new_index= np.arange(0,len(moduli_root),1)
                df_moduli_root=df_moduli_root.reindex(new_index)
                
            if len(moduli) > len(df_moduli):
                #print("hit it, maxindex", len(moduli_root)-1)
                new_index= np.arange(0,len(moduli),1)
                df_moduli=df_moduli.reindex(new_index)
                          
            df_moduli_root[method_name]=pd.Series(moduli_root)
            df_moduli[method_name]=pd.Series(moduli)
            print(moduli)
            all_qmoduli=np.hstack((all_qmoduli,moduli_root)).ravel()
            relq=np.zeros(len(designed_relq))
            for value in moduli_root:  
                index, value2=find_nearest(designed_relq, value=value)
                relq[index]=1   
            df_continuousq[method_name]=relq
        except AttributeError:
            raise NotImplementedError("Class `{}` does not implement `{}`".format(SPACEGROUP.__class__.__name__, method_name))
 

#check which spacegroups are identical in the analyzed region, based on moduli_root
identical_spacegroups=[]
for couple in ([(i, j) for i,j in combinations(df_moduli_root, 2) if df_moduli_root[i].equals(df_moduli_root[j])]):
    #print("Identical spacegroups",identical_spacegroups)
    i=couple[0]
    j=couple[1]
    if len(identical_spacegroups)==0:
        identical_spacegroups.append(i)
        identical_spacegroups.append(j)
        #print("added both", i,j)
    elif i in identical_spacegroups and j in identical_spacegroups:
        #print("added none")
        continue
    elif i in identical_spacegroups and not j in identical_spacegroups:
        identical_spacegroups.append(j)
        #print("added", j)
    elif not i in identical_spacegroups and j in identical_spacegroups:
        #print("added", i)
        identical_spacegroups.append(i)
    elif not i in identical_spacegroups and not j in identical_spacegroups:
        #print("added both", i,j)
        identical_spacegroups.append(i)
        identical_spacegroups.append(j)
             
a=48 #6.5
b=60
c=1 #0.5
d=1 #0.1
markersize=40 #s=12
fontsize_moduli=12 #4.5
fontsize_spacegroup=23 #4.5
for key in df_moduli_root.keys(): 
    print(key)
    if not key.split("spacegroup_")[1] in ["221", "225", "229"]: continue
    if key.split("spacegroup_")[1]=="221": 
        color="k"
        marker="v"
    if key.split("spacegroup_")[1]=="225": 
        color="grey"
        marker="o"
    if key.split("spacegroup_")[1]=="229": 
        color="lightgrey"
        marker="D"
    if key in identical_spacegroups and key==identical_spacegroups[5]:
        print(key)
        plt.text(0.5,a, gemmi.find_spacegroup_by_number(int(key.split("spacegroup_")[1])).hm.replace(" ", ""), fontsize=fontsize_spacegroup, horizontalalignment="left")
        plt.scatter(df_moduli_root[key],[a]*len(df_moduli_root[key]),alpha=1, s=markersize,marker=marker, color=color) #,label="#"+key.split("spacegroup_")[1]
        for index,modulus in enumerate(df_moduli[key].values[np.isfinite(df_moduli[key].values)]):
            plt.text(df_moduli_root[key].iloc[index],b, str(int(modulus)), fontsize=fontsize_moduli, horizontalalignment="center") #a*np.exp(d)
        a=a/np.exp(c)
        b=b/np.exp(d)
    elif key in identical_spacegroups and key!=identical_spacegroups[5]: #select spage group 229, Im-3m
        #print("another identical spacegroup was already plotted") 
        continue
    else:
        print(key)
        plt.text(0.5,a, gemmi.find_spacegroup_by_number(int(key.split("spacegroup_")[1])).hm.replace(" ", ""), fontsize=fontsize_spacegroup, horizontalalignment="left")
        plt.scatter(df_moduli_root[key],[a]*len(df_moduli_root[key]),alpha=1, s=markersize,marker=marker, color=color) #,label="#"+key.split("spacegroup_")[1]
        for index,modulus in enumerate(df_moduli[key].values[np.isfinite(df_moduli[key].values)]):
            plt.text(df_moduli_root[key].iloc[index],b, str(int(modulus)), fontsize=fontsize_moduli, horizontalalignment="center")
        a=a/np.exp(c)
        b=b/np.exp(d)
 
all_qmoduli=np.unique(np.round(all_qmoduli,7)) 
for line in all_qmoduli:
   plt.axvline(x = line, color = 'grey',linestyle="-", alpha=0.3)   
   
print("identical space groups within that qrange ", identical_spacegroups)
plt.ylim(1e-4,1e2)
plt.xlim(0.3,6)
plt.yscale("log")
plt.xscale("log")

#analysis region
starting_point=0.001#0.055
stopping_point=0.25 #0.1   
   
#peak detection parameters
minimum_height=0
prominence=0.001
peakwidth=9

#signal processing parameters (smoothing with Savitzky-Golay filter)
width = 5 #must be an odd number
polyorder = 1   

#%%%


scalecolor="green"
folder="C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/"

a=0
peakpositions=[]
background=[]

for filename in os.listdir(folder):
    
    if filename.endswith(".dat"):  #exclude all other datatypes that may be present in the folder
        print("Data processing for SAXS data of file "+filename)
       
        #fig=plt.figure (num=a,figsize=(15,15), dpi=400)  
        
        if "394" in filename: 
            scalecolor="darkgreen"
            color="teal"
        if "400" in filename: 
            scalecolor="darkorange"
            color="saddlebrown"
        if "404" in filename: 
            scalecolor="turquoise"
            color="mediumaquamarine"
        if "406" in filename: 
            scalecolor="yellow"
            color="gold"
            
        print("Scalecolor: " +scalecolor)
        
        #Read in files
        data=pd.read_csv(folder+filename, sep='\t', header=0, engine='python')
        if np.all(data[data.keys()[1]].values<0): continue
        
        #smooth the curves
        smoothed_data=savgol_filter(data[data.keys()[1]].values, width, polyorder = polyorder, deriv=0)

        #cut the data to the range defined above to avoid influence of noisy ends
        x=data['q[nm-1]'].values 
        x_precut=[i for i in x if i >=starting_point] 
        precut_from=len(x)-len(x_precut)
        x_cut=[i for i in x if i <= stopping_point] 
        cutoff=len(x_cut)
        
        #find the peaks in the curve
        peaks, _ = find_peaks(np.log(smoothed_data[:cutoff]), prominence=prominence, width=peakwidth)
        if not len(peaks)>0: continue
        #find the prominence of the peaks
        prominences = peak_prominences(smoothed_data[:cutoff], peaks)[0] 
        maximum_promenance=max(prominences)
        
        #determine the main peaks characteristics
        main_peak_index= peaks[prominences[np.arange(0,len(peaks))]==maximum_promenance][0] #peak index in qvalues
        main_peak_number=np.where(prominences[np.arange(0,len(peaks))]==maximum_promenance) #peak number in peaks array
        main_peak=data['q[nm-1]'][peaks[main_peak_number][0]] #qvalue
        
        #determine the peak height etc.
        for index,peak  in enumerate(peaks):   
            if prominences[index]>0.01:
                print("Peak in SAXS at ", round(data['q[nm-1]'][peak]/main_peak,7), ", equal to ", str(round(2*np.pi/data['q[nm-1]'][peak],2)), "nm, Peak prominence ",  prominences[index])
                peakpositions.append(round(data['q[nm-1]'][peak],7))
                #plt.scatter(data['q[nm-1]'][peak]/main_peak,data[data.keys()[1]][peak]/data[data.keys()[1]][peaks[main_peak_number][0]], marker="d",s=markersize,color=color)            
        a+=1
       
        #prepare data for plotting
        x=np.array(data['q[nm-1]'][precut_from:cutoff])
        x_relative=x/main_peak
        y=np.array(smoothed_data[precut_from:cutoff])  
        y_pluserror=(y+data.error.values[precut_from:cutoff])/smoothed_data[peaks[main_peak_number][0]] #/data[data.keys()[1]][peaks[main_peak_number][0]]
        y_minuserror=(y-data.error.values[precut_from:cutoff])/smoothed_data[peaks[main_peak_number][0]] #-data.error.values[precut_from:cutoff]/data[data.keys()[1]][peaks[main_peak_number][0]]
        curve=plt.plot(x_relative,y/smoothed_data[peaks[main_peak_number][0]] , "-",color=color, lw=3, label="exp. green scale") #normalize spectrum to main peak
        curve_fill=plt.fill_between(x_relative, y_minuserror, y_pluserror ,color=color, alpha=0.2,label="exp. error")


# =============================================================================
#         #%%%
#         
#         """FIT CURVES"""  
#         print("Fit "+scalecolor+" curve with main peak and first two peaks")         
# 
#         """Porod + offset + three split Pseudo-Voigt Peaks"""
#         regionstart=0.35 #0.5
#         regionend=10
#         regionstart_index=len(x_relative[x_relative<regionstart]) #np.where(x_relative<regionstart)[0][-1]
#         regionend_index=len(x_relative[x_relative<regionend])
#         x=x_relative[regionstart_index:regionend_index]
#         y=y/data[data.keys()[1]][peaks[main_peak_number][0]]
#         y=y[regionstart_index:regionend_index]
#         
#         powerLaw=PowerLawModel(prefix="POW_")
#         params=powerLaw.make_params()
#         params['POW_amplitude'].set(value=0.01, min=0,vary=True)
#         params['POW_exponent'].set(value=-2.9,  vary=True)
#         
#         constant=ConstantModel(prefix="C_")
#         params.update(constant.make_params())
#         params['C_c'].set(value=0, min=0, vary=True)
#         
#         pseudoVoigt1 = PseudoVoigtModel(prefix='PV1_') 
#         params.update(pseudoVoigt1.make_params())
#         params['PV1_center'].set(value=1, vary=True) #round(data['q[nm-1]'][peaks[0]]/main_peak,2)
#         params['PV1_amplitude'].set(value=0.1, min=0)
#         params['PV1_sigma'].set(value=0.1)
#         params['PV1_fraction'].set(value=0.5)
#         # =============================================================================
#         # params['PV1_fwhm'].set(value=0.13, min=0.001, vary=True)
#         # params['PV1_height'].set(value=0, vary=True)
#         # =============================================================================
#         
#         pseudoVoigt2 = PseudoVoigtModel(prefix='PV2_') 
#         params.update(pseudoVoigt2.make_params())
#         params['PV2_center'].set(value=1.5, vary=True) #round(data['q[nm-1]'][peaks[1]]/main_peak,2), 
#         params['PV2_amplitude'].set(value=0.1, min=0)
#         params['PV2_sigma'].set(value=0.1)
#         params['PV2_fraction'].set(value=0.5, vary=True)
#         # =============================================================================
#         # params['PV2_fwhm'].set(value=0.1, min=0.01, vary=True)
#         # params['PV2_height'].set(value=0, vary=True)
#         # =============================================================================
#         
#         pseudoVoigt3 = PseudoVoigtModel(prefix='PV3_') 
#         params.update(pseudoVoigt3.make_params())
#         params['PV3_center'].set(value=2.5, vary=True, min=1.3)
#         params['PV3_amplitude'].set(value=0.1, min=0)
#         params['PV3_sigma'].set(value=0.05)
#         params['PV3_fraction'].set(value=0.5, vary=True)
#         # =============================================================================
#         # params['PV3_fwhm'].set(value=0.06, min=0.01, vary=True)
#         # params['PV3_height'].set(value=0, vary=True)
#         # =============================================================================
#         
# 
#         pseudoVoigt4 = PseudoVoigtModel(prefix='PV4_') 
#         params.update(pseudoVoigt4.make_params())
#         params['PV4_center'].set(value=3, vary=True, min=1.5)
#         params['PV4_amplitude'].set(value=0.2, min=0)
#         params['PV4_sigma'].set(value=0.05)
#         params['PV4_fraction'].set(value=0.5, vary=True)
#         # =============================================================================
#         # params['PV4_fwhm'].set(value=0.06, min=0.01, vary=True)
#         # params['PV4_height'].set(value=0, vary=True)
#         # =============================================================================
#                 
#         #%%%
#         
#         model = powerLaw + constant  + pseudoVoigt1 + pseudoVoigt2 + pseudoVoigt3  + pseudoVoigt4 
#         
#         init = model.eval(params, x=x)
#         out = model.fit(y, params, x=x)
#         comps = out.eval_components(x=x)
#         
#         fit=plt.plot(x, out.best_fit, '--', label='LSF', color="black", lw=2) # 
#         #plt.plot(x, y-out.best_fit, '-', label='residual', color="grey")
# # =============================================================================
# #         plt.plot(x, comps['POW_'], '-.', label=r'$I_0q^{-s}}$', color=color, alpha=0.5)
# #         plt.plot(x, comps['PV1_'], '--', label=r'P-V', color=color, alpha=0.5) 
# #         plt.plot(x, comps['PV2_'], '--',  color=color, alpha=0.5) #label='PV2',
# #         plt.plot(x, comps['PV3_'], '--', color=color, alpha=0.5)
# #         plt.plot(x, comps['PV4_'], '--', color=color, alpha=0.5)
# # =============================================================================
# 
# 
#         minimum_amplitude=0.0001
#         marker="v"
#         markersize=70
#         markerposition=1.5
#         if out.params['PV1_amplitude'].value >  minimum_amplitude:
#             plt.scatter(out.params['PV1_center'].value, markerposition, marker=marker,s=markersize,color=color, edgecolors="k", facecolors=color)#markersize
#         if out.params['PV2_amplitude'].value >  minimum_amplitude:   
#             plt.scatter(out.params['PV2_center'].value, markerposition, marker=marker, s=markersize, color=color, edgecolors="k",facecolors=color)
#         if out.params['PV3_amplitude'].value >  minimum_amplitude:  
#             plt.scatter(out.params['PV3_center'].value, markerposition, marker=marker, s=markersize, color=color, edgecolors="k",facecolors=color)
#         if out.params['PV4_amplitude'].value >  minimum_amplitude:  
#             fit_peaks=plt.scatter(out.params['PV4_center'].value, markerposition, marker=marker, s=markersize, color=color,edgecolors="k", facecolors=color,label="PV")
#         print(out.fit_report(min_correl=0.5))
#         
# # =============================================================================
# #         
# #         fitted_center_q1=main_peak*out.params['PV1_center'].value
# #         fitted_center_q1_error=0.0005 #estimated error
# #         
# #         fitted_center_d1=2*np.pi/fitted_center_q1
# #         fitted_center_d1_error=int(2*np.pi/(fitted_center_q1**2)*fitted_center_q1_error)+1 #Gaussian error calculation first talyor expansion
# #         
# #         fwhm1=out.params['PV1_fwhm'].value
# #         fitted_FWHM_q1=out.params['PV1_fwhm'].value*fitted_center_q1 #deltaq
# #         fitted_FWHM_q1_error=fitted_FWHM_q1*0.0015 #0.15% error
# #         
# #         print("PV1+ center, center error, FWHM, FWHM error in q: ", fitted_center_q1, fitted_center_q1_error,fitted_FWHM_q1,fitted_FWHM_q1_error)
# #         print("PV1+ centering d: ", fitted_center_d1)
# #         
# #         #apply Scherrer equation tau=2*np.pi*Scherrer_constant/q
# #         def theta(qvalue, lambda_Xray):
# #             return np.arcsin(qvalue*lambda_Xray/(4*np.pi))
# #         
# #         lambda_Xrays=0.1e-9 #in nm
# #         theta1=theta(fitted_center_q1-fitted_FWHM_q1/2,lambda_Xrays)
# #         theta2=theta(fitted_center_q1+fitted_FWHM_q1/2,lambda_Xrays)
# #         delta_theta=theta2-theta1
# #         theta_peak=theta(main_peak, lambda_Xrays)
# #         
# #         #Scherrer euquation for crystallite size
# #         Scherrer_constant=0.9
# #         tau1=Scherrer_constant*lambda_Xrays/(delta_theta*np.cos(theta_peak))
# #         
# #         #apply reformulated Scherrer equation 
# #         tau2=2*np.pi*Scherrer_constant/fitted_FWHM_q1
# #         print("coherence length Scherrer ", tau2, " nm")
# #         error_tau2= 2*np.pi*Scherrer_constant/(fitted_FWHM_q1**2)*fitted_FWHM_q1_error
# #         print("error coherence length ", error_tau2)
# # 
# # =============================================================================
# =============================================================================
  

from matplotlib.lines import Line2D
custom_lines = [Line2D([0], [0], color="teal", lw=4),
                Line2D([0], [0], color="mediumseagreen", lw=4),
                Line2D([0], [0], color="saddlebrown", lw=4),
                Line2D([0], [0], color="gold", lw=4)]


plt.legend(custom_lines, ['darkgreenblue', 'turquoise', 'darkbrown', "yellow"],loc="lower left", ncol=1, columnspacing=0,facecolor=None, framealpha=0)  


plt.xscale("log")
plt.yscale("log")   
 
ax=plt.gca()
plt.gca().xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
plt.ticklabel_format(axis='x', style='plain',scilimits=None, useOffset=None, useLocale=None, useMathText=None)
plt.xticks([0.5,1,2,4,6])
plt.ylim(1e-3,1e2)
plt.xlim(0.5,4)
plt.tick_params(direction='inout', which="both", length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 

plt.xlabel(r"q/q$_\mathdefault{peak}$")
plt.ylabel(r'I(q)/I(q$_\mathdefault{peak}$)')



plt.savefig(folder+"/Plot_SAXS_result.pdf", dpi=400, transparent=True, bbox_inches='tight')
plt.savefig(folder+"/Plot_SAXS_result.png", dpi=400, transparent=True, bbox_inches='tight')




