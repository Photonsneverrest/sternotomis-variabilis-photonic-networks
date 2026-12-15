# -*- coding: utf-8 -*-
"""
Created on Sun Dec 17 22:57:31 2023

@author: Bauernfe
"""

import matplotlib.pyplot as plt 
import pandas as pd 
import numpy as np

import matplotlib as mpl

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

file = pd.read_excel('Y:/NiklasSchwarz/SEM/S.Variabilis/Svariabilis_scale_geometry_analysis.xlsx') 

"Dargreen"
darkgreen_scale_length=file['DG (blue - darkgreen) scales'].values[1:24]
darkgreen_scale_width=file['Unnamed: 2'].values[1:13]
darkgreen_scale_thickness=file['Unnamed: 3'].values[1:13]

"Turquoise"
turquoise_scale_length=file['turquoise scales'].values[1:24]
turquoise_scale_width=file['Unnamed: 5'].values[1:13]
turquoise_scale_thickness=file['Unnamed: 6'].values[1:13]

"Yellow"
yellow_scale_length=file['yellow scales'].values[1:24]
yellow_scale_width=file['Unnamed: 8'].values[1:13]
yellow_scale_thickness=file['Unnamed: 9'].values[1:13]

"Darkbrown"
darkbrown_scale_length=file['orange (darkbrown) scales'].values[1:24]
darkbrown_scale_width=file['Unnamed: 11'].values[1:13]
darkbrown_scale_thickness=file['Unnamed: 12'].values[1:13]


#%%%

colors = [[51/255,153/255,153/255],[155/255,211/255,175/255], [251/255,222/255,140/255], [204/255,102/255,51/255]]
size=(3,6)

fig1, ax1 = plt.subplots(figsize=size,dpi=400)

data=[darkgreen_scale_length,turquoise_scale_length,yellow_scale_length,darkbrown_scale_length]

# Creating axes instance
bp = ax1.boxplot(data, patch_artist = True, notch =False)

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)

# changing color and linewidth of
# whiskers
for whisker in bp['whiskers']:
    whisker.set(color ='k',linewidth = 1.5,linestyle =":")

# changing color and linewidth of
# caps
for cap in bp['caps']:cap.set(color ="k",linewidth = 2)

# changing color and linewidth of
# medians
for median in bp['medians']:median.set(color ='k',linewidth = 2)

# changing style of fliers
for flier in bp['fliers']:flier.set(marker ='D',color ='k',alpha = 0.5)
    
# x-axis labels
ax1.set_xticklabels(['B', 'T','Y', 'O'])

# Removing top axes and right axes
# ticks
ax1.get_xaxis().tick_bottom()
ax1.get_yaxis().tick_left()
    

# =============================================================================
# for i in [1,2,3,4]:
#     y = data[i-1]
#     # Add some random "jitter" to the x-axis
#     #x = np.random.normal(i, 0.04, size=len(y))
#     x = np.random.normal(i, 0.04, size=len(y))-0.3
#     plt.plot(x, y, 'k.', alpha=0.2)
# =============================================================================
    
plt.ylabel("scale length [$\mathrm{\mu}$m]") 
#plt.ylim(40,160)
plt.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_length_statistics.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_length_statistics.png", transparent=True, bbox_inches='tight', dpi=400)
 
plt.show()
plt.close()

fig2, ax1 = plt.subplots(figsize=size,dpi=400)

data=[darkgreen_scale_width,turquoise_scale_width,yellow_scale_width,darkbrown_scale_width]

# Creating axes instance
bp = ax1.boxplot(data, patch_artist = True, notch =False)

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)

# changing color and linewidth of
# whiskers
for whisker in bp['whiskers']:
    whisker.set(color ='k',linewidth = 1.5,linestyle =":")

# changing color and linewidth of
# caps
for cap in bp['caps']:cap.set(color ="k",linewidth = 2)

# changing color and linewidth of
# medians
for median in bp['medians']:median.set(color ='k',linewidth = 2)

# changing style of fliers
for flier in bp['fliers']:flier.set(marker ='D',color ='k',alpha = 0.5)
    
# x-axis labels
ax1.set_xticklabels(['B', 'T','Y', 'O'])

# Removing top axes and right axes
# ticks
ax1.get_xaxis().tick_bottom()
ax1.get_yaxis().tick_left()
    

# =============================================================================
# for i in [1,2,3,4]:
#     y = data[i-1]
#     # Add some random "jitter" to the x-axis
#     #x = np.random.normal(i, 0.04, size=len(y))
#     x = np.random.normal(i, 0.04, size=len(y))-0.3
#     plt.plot(x, y, 'k.', alpha=0.2)
# =============================================================================
    
plt.ylabel("scale width [$\mathrm{\mu}$m]") 
#plt.ylim(5,25)
plt.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_width_statistics.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_width_statistics.png", transparent=True, bbox_inches='tight', dpi=400)
 
plt.show()
plt.close()

fig3, ax1 = plt.subplots(figsize=size,dpi=400)

data=[darkgreen_scale_thickness,turquoise_scale_thickness,yellow_scale_thickness,darkbrown_scale_thickness]

# Creating axes instance
bp = ax1.boxplot(data, patch_artist = True, notch =False)

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)

# changing color and linewidth of
# whiskers
for whisker in bp['whiskers']:
    whisker.set(color ='k',linewidth = 1.5,linestyle =":")

# changing color and linewidth of
# caps
for cap in bp['caps']:cap.set(color ="k",linewidth = 2)

# changing color and linewidth of
# medians
for median in bp['medians']:median.set(color ='k',linewidth = 2)

# changing style of fliers
for flier in bp['fliers']:flier.set(marker ='D',color ='k',alpha = 0.5)
    
# x-axis labels
ax1.set_xticklabels(['B', 'T','Y', 'O'])

# Removing top axes and right axes
# ticks
ax1.get_xaxis().tick_bottom()
ax1.get_yaxis().tick_left()
    

# =============================================================================
# for i in [1,2,3,4]:
#     y = data[i-1]
#     # Add some random "jitter" to the x-axis
#     #x = np.random.normal(i, 0.04, size=len(y))
#     x = np.random.normal(i, 0.04, size=len(y))-0.3
#     plt.plot(x, y, 'k.', alpha=0.2)
# =============================================================================
    
plt.ylabel("scale thickness [$\mathrm{\mu}$m]") 
plt.ylim(2,10)
plt.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_thickness_statistics.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("Y:/NiklasSchwarz/SEM/S.Variabilis/Scale_thickness_statistics.png", transparent=True, bbox_inches='tight', dpi=400)
 
plt.show()
plt.close()
