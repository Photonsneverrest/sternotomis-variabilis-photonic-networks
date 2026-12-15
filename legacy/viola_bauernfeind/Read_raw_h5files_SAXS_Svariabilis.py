# -*- coding: utf-8 -*-
"""
Created on Tue Oct 11 10:07:38 2022

@author: Bauernfe
"""
#import the needed modules
import numpy as np #general array handling and mathematical functions
import sys #system operation, program run control
import matplotlib.pyplot as plt #plotting
import matplotlib.pyplot as mpl #plotting
import h5py
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap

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

""" DARKGREEN SCALE"""
filepath='C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Beetle_eiger2_00394_norm_cavehv.h5'

colors = [(0, 0,0), (58/255, 127/255, 135/255), (255/255,255/255,255/255)]  # R -> G -> B
n_bin = 100  # Discretizes the interpolation into bins
cmap_name = 'my_list'
cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bin)


hf = h5py.File(filepath, 'r')
def traverse_datasets(filepath):

    def h5py_dataset_iterator(g, prefix=''):
        for key in g.keys():
            #print(key)
            item = g[key]
            path = f'{prefix}/{key}'
            if isinstance(item, h5py.Dataset): # test for dataset
                yield (path, item)
            elif isinstance(item, h5py.Group): # test for group (go down)
                yield from h5py_dataset_iterator(item, path)

    for path, _ in h5py_dataset_iterator(filepath):
        yield path

# =============================================================================
# with h5py.File(filepath, 'r') as f:
#     for dset in traverse_datasets(f):
#         print(dset)
#         for (f_name,f_type) in f[dset].dtype.descr:
#             print(f_name)  
#             dset_obj = f[dset]  
#             # this returns a NumPy array:
#             dset_arr = f[dset][()] 
#             print(dset_arr)
#             print("\n")
# =============================================================================
                            
scattering_data = hf.get('/entry_0000/saxsutilities/data/array')[()]
center1=hf.get('/entry_0000/saxsutilities/data/header_array/center_1')[()]
center2=hf.get('/entry_0000/saxsutilities/data/header_array/center_2')[()]
wavelength=hf.get('/entry_0000/saxsutilities/data/header_array/wavelength')[()]
xpixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_1')[()]
ypixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_2')[()]

x_center=int(round(920.593,0))
y_center=int(round(995.000,0))

height=scattering_data.shape[1]
width=scattering_data.shape[2]

nr_pix_x=width-x_center 
nr_pix_y=height-y_center 

maxqvalue=0.24775155
q_value_per_pixel=maxqvalue/np.sqrt(nr_pix_x**2+nr_pix_y**2) #in nm^-1
cut_off_qvalue=0.07
cut_off_pixels=int(cut_off_qvalue/q_value_per_pixel)

xvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)
yvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)

#X, Y = np.meshgrid(np.arange(0,width), np.arange(0,height))
X, Y = np.meshgrid(np.arange(x_center-x_center,x_center+x_center), np.arange(y_center-y_center,y_center+y_center))
X, Y = np.meshgrid(xvalues, yvalues)


#Plot the data
Z=scattering_data[9][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  


#set constant background for logarithmic scaling to avoid negative numbers and white spots
Z[Z < 1] = 1

plt.figure(num=0,figsize=(6.4,6),dpi=400)
im=plt.pcolormesh(X, Y, np.log(Z),cmap=cmap, edgecolors="face", rasterized=True) 
#plt.scatter(0.0268842038,0, color="red")
plt.gca().set_aspect('equal', adjustable='box')
#plt.axis('equal')
plt.xlabel(r"$\mathdefault{q \: [nm^{-1}]}$")
plt.ylabel(r"$\mathdefault{q \: [nm^{-1}]}$")

ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.2)  

filterednlogZ=np.nan_to_num(np.log(Z), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
filtered_nonzero_logZ=np.unique(filterednlogZ)[np.nonzero(np.unique(filterednlogZ))]

cbar = plt.colorbar(im, cax=cax,ticks=[np.min(filtered_nonzero_logZ),np.max(filtered_nonzero_logZ)]) 
cbar.ax.set_ylabel(r'$\mathdefault{ln(I(q))}$', rotation=90, labelpad=-50)

ax.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
ax.set_xlim(-0.1,0.1)
ax.set_ylim(-0.1,0.1)

plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_darkgreen.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_darkgreen.png", transparent=True, bbox_inches='tight', dpi=400)


plt.show()
plt.close()

# =============================================================================
# for frame in range(0,scattering_data.shape[0]):
#     #Z = scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     Z=scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     fig=plt.plot(figsize=(6.4, 6), dpi=400)
#     plt.pcolormesh(X, Y, np.log(Z),cmap="viridis", edgecolors="face") 
#     #plt.scatter(x_center, y_center, color="red")
#     plt.gca().set_aspect('equal', adjustable='box')
#     #plt.axis('equal')
#     plt.title("Frame nr "+str( frame+1))
#     plt.xlabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.ylabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.show()
#     plt.close()
# =============================================================================




#%%%

""" Darkorange SCALE"""
filepath='C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Beetle_eiger2_00400_norm_cavehv.h5'


colors = [(0, 0,0), (170/255, 114/255, 41/255), (255/255,255/255,255/255)]  # R -> G -> B
n_bin = 100  # Discretizes the interpolation into bins
cmap_name = 'my_list'
cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bin)

hf = h5py.File(filepath, 'r')
# =============================================================================
# with h5py.File(filepath, 'r') as f:
#     for dset in traverse_datasets(f):
#         print(dset)
#         for (f_name,f_type) in f[dset].dtype.descr:
#             print(f_name)  
#             dset_obj = f[dset]  
#             # this returns a NumPy array:
#             dset_arr = f[dset][()] 
#             print(dset_arr)
#             print("\n")
# =============================================================================
                            
scattering_data = hf.get('/entry_0000/saxsutilities/data/array')[()]
center1=hf.get('/entry_0000/saxsutilities/data/header_array/center_1')[()]
center2=hf.get('/entry_0000/saxsutilities/data/header_array/center_2')[()]
wavelength=hf.get('/entry_0000/saxsutilities/data/header_array/wavelength')[()]
xpixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_1')[()]
ypixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_2')[()]

x_center=int(round(920.593,0))
y_center=int(round(995.000,0))

height=scattering_data.shape[1]
width=scattering_data.shape[2]

nr_pix_x=width-x_center 
nr_pix_y=height-y_center 

maxqvalue=0.24775155
q_value_per_pixel=maxqvalue/np.sqrt(nr_pix_x**2+nr_pix_y**2) #in nm^-1
cut_off_qvalue=0.07
cut_off_pixels=int(cut_off_qvalue/q_value_per_pixel)

xvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)
yvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)

#X, Y = np.meshgrid(np.arange(0,width), np.arange(0,height))
X, Y = np.meshgrid(np.arange(x_center-x_center,x_center+x_center), np.arange(y_center-y_center,y_center+y_center))
X, Y = np.meshgrid(xvalues, yvalues)


#Plot the data
Z=scattering_data[20][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  

#set constant background for logarithmic scaling to avoid negative numbers and white spots
Z[Z < 1] = 1

plt.figure(num=0,figsize=(6.4,6),dpi=400)
im=plt.pcolormesh(X, Y, np.log(Z),cmap=cmap, edgecolors="face", rasterized=True) 
#plt.scatter(0.0268842038,0, color="red")
plt.gca().set_aspect('equal', adjustable='box')
#plt.axis('equal')
plt.xlabel(r"$\mathdefault{q \: [nm^{-1}]}$")
plt.ylabel(r"$\mathdefault{q \: [nm^{-1}]}$")

ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.2)  

filterednlogZ=np.nan_to_num(np.log(Z), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
filtered_nonzero_logZ=np.unique(filterednlogZ)[np.nonzero(np.unique(filterednlogZ))]

cbar = plt.colorbar(im, cax=cax,ticks=[np.min(filtered_nonzero_logZ),np.max(filtered_nonzero_logZ)]) 
cbar.ax.set_ylabel(r'$\mathdefault{ln(I(q))}$', rotation=90, labelpad=-50)

ax.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
ax.set_xlim(-0.1,0.1)
ax.set_ylim(-0.1,0.1)

plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_darkorange.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_darkorange.png", transparent=True, bbox_inches='tight', dpi=400)

plt.show()
plt.close()

# =============================================================================
# for frame in range(0,scattering_data.shape[0]):
#     #Z = scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     Z=scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     fig=plt.plot(figsize=(6.4, 6), dpi=400)
#     plt.pcolormesh(X, Y, np.log(Z),cmap="viridis", edgecolors="face") 
#     #plt.scatter(x_center, y_center, color="red")
#     plt.gca().set_aspect('equal', adjustable='box')
#     #plt.axis('equal')
#     plt.title("Frame nr "+str( frame+1))
#     plt.xlabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.ylabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.show()
#     plt.close()
# =============================================================================



#%%%

""" Turquoise SCALE"""
filepath='C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Beetle_eiger2_00404_norm_cavehv.h5'


colors = [(0, 0,0), (47/255, 224/255, 171/255), (255/255,255/255,255/255)] # R -> G -> B
n_bin = 100  # Discretizes the interpolation into bins
cmap_name = 'my_list'
cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bin)

hf = h5py.File(filepath, 'r')

# =============================================================================
# with h5py.File(filepath, 'r') as f:
#     for dset in traverse_datasets(f):
#         print(dset)
#         for (f_name,f_type) in f[dset].dtype.descr:
#             print(f_name)  
#             dset_obj = f[dset]  
#             # this returns a NumPy array:
#             dset_arr = f[dset][()] 
#             print(dset_arr)
#             print("\n")
# =============================================================================
                            
scattering_data = hf.get('/entry_0000/saxsutilities/data/array')[()]
center1=hf.get('/entry_0000/saxsutilities/data/header_array/center_1')[()]
center2=hf.get('/entry_0000/saxsutilities/data/header_array/center_2')[()]
wavelength=hf.get('/entry_0000/saxsutilities/data/header_array/wavelength')[()]
xpixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_1')[()]
ypixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_2')[()]

x_center=int(round(920.593,0))
y_center=int(round(995.000,0))

height=scattering_data.shape[1]
width=scattering_data.shape[2]

nr_pix_x=width-x_center 
nr_pix_y=height-y_center 

maxqvalue=0.24775155
q_value_per_pixel=maxqvalue/np.sqrt(nr_pix_x**2+nr_pix_y**2) #in nm^-1
cut_off_qvalue=0.07
cut_off_pixels=int(cut_off_qvalue/q_value_per_pixel)

xvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)
yvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)

#X, Y = np.meshgrid(np.arange(0,width), np.arange(0,height))
X, Y = np.meshgrid(np.arange(x_center-x_center,x_center+x_center), np.arange(y_center-y_center,y_center+y_center))
X, Y = np.meshgrid(xvalues, yvalues)


#Plot the data
Z=scattering_data[8][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  

#set constant background for logarithmic scaling to avoid negative numbers and white spots
Z[Z < 1] = 1

plt.figure(num=0,figsize=(6.4,6),dpi=400)
im=plt.pcolormesh(X, Y, np.log(Z),cmap=cmap, edgecolors="face", rasterized=True) 
#plt.scatter(0.0268842038,0, color="red")
plt.gca().set_aspect('equal', adjustable='box')
#plt.axis('equal')
plt.xlabel(r"$\mathdefault{q \: [nm^{-1}]}$")
plt.ylabel(r"$\mathdefault{q \: [nm^{-1}]}$")

ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.2)  

filterednlogZ=np.nan_to_num(np.log(Z), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
filtered_nonzero_logZ=np.unique(filterednlogZ)[np.nonzero(np.unique(filterednlogZ))]

cbar = plt.colorbar(im, cax=cax,ticks=[np.min(filtered_nonzero_logZ),np.max(filtered_nonzero_logZ)]) 
cbar.ax.set_ylabel(r'$\mathdefault{ln(I(q))}$', rotation=90, labelpad=-50)

ax.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
ax.set_xlim(-0.1,0.1)
ax.set_ylim(-0.1,0.1)

plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_turquoise.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_turquoise.png", transparent=True, bbox_inches='tight', dpi=400)

plt.show()
plt.close()

# =============================================================================
# for frame in range(0,scattering_data.shape[0]):
#     #Z = scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     Z=scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     fig=plt.plot(figsize=(6.4, 6), dpi=400)
#     plt.pcolormesh(X, Y, np.log(Z),cmap="viridis", edgecolors="face") 
#     #plt.scatter(x_center, y_center, color="red")
#     plt.gca().set_aspect('equal', adjustable='box')
#     #plt.axis('equal')
#     plt.title("Frame nr "+str( frame+1))
#     plt.xlabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.ylabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.show()
#     plt.close()
# =============================================================================



#%%%

""" Yellow SCALE"""
filepath='C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Beetle_eiger2_00406_norm_cavehv.h5'

colors = [(0,0,0), (240/255, 169/255,29/255), (255/255,255/255,255/255)]  # R -> G -> B
n_bin = 100  # Discretizes the interpolation into bins
cmap_name = 'my_list'
cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bin)

hf = h5py.File(filepath, 'r')


# =============================================================================
# with h5py.File(filepath, 'r') as f:
#     for dset in traverse_datasets(f):
#         print(dset)
#         for (f_name,f_type) in f[dset].dtype.descr:
#             print(f_name)  
#             dset_obj = f[dset]  
#             # this returns a NumPy array:
#             dset_arr = f[dset][()] 
#             print(dset_arr)
#             print("\n")
# =============================================================================
                            
scattering_data = hf.get('/entry_0000/saxsutilities/data/array')[()]
center1=hf.get('/entry_0000/saxsutilities/data/header_array/center_1')[()]
center2=hf.get('/entry_0000/saxsutilities/data/header_array/center_2')[()]
wavelength=hf.get('/entry_0000/saxsutilities/data/header_array/wavelength')[()]
xpixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_1')[()]
ypixelsize=hf.get('/entry_0000/saxsutilities/data/header_array/psize_2')[()]

x_center=int(round(920.593,0))
y_center=int(round(995.000,0))

height=scattering_data.shape[1]
width=scattering_data.shape[2]

nr_pix_x=width-x_center 
nr_pix_y=height-y_center 

maxqvalue=0.24775155
q_value_per_pixel=maxqvalue/np.sqrt(nr_pix_x**2+nr_pix_y**2) #in nm^-1
cut_off_qvalue=0.07
cut_off_pixels=int(cut_off_qvalue/q_value_per_pixel)

xvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)
yvalues=q_value_per_pixel*np.arange(0-cut_off_pixels,0+cut_off_pixels)

#X, Y = np.meshgrid(np.arange(0,width), np.arange(0,height))
X, Y = np.meshgrid(np.arange(x_center-x_center,x_center+x_center), np.arange(y_center-y_center,y_center+y_center))
X, Y = np.meshgrid(xvalues, yvalues)


#Plot the data
Z=scattering_data[0][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  

#set constant background for logarithmic scaling to avoid negative numbers and white spots
Z[Z < 1] = 1

plt.figure(num=0,figsize=(6.4,6),dpi=400)
im=plt.pcolormesh(X, Y, np.log(Z),cmap=cmap, edgecolors="face", rasterized=True) 
#plt.scatter(0.0268842038,0, color="red")
plt.gca().set_aspect('equal', adjustable='box')
#plt.axis('equal')
plt.xlabel(r"$\mathdefault{q \: [nm^{-1}]}$")
plt.ylabel(r"$\mathdefault{q \: [nm^{-1}]}$")

ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.2)  

filterednlogZ=np.nan_to_num(np.log(Z), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
filtered_nonzero_logZ=np.unique(filterednlogZ)[np.nonzero(np.unique(filterednlogZ))]

cbar = plt.colorbar(im, cax=cax,ticks=[np.min(filtered_nonzero_logZ),np.max(filtered_nonzero_logZ)]) 
cbar.ax.set_ylabel(r'$\mathdefault{ln(I(q))}$', rotation=90, labelpad=-50)

ax.tick_params(direction='inout', length=6, width=1, colors='k',grid_color='r', grid_alpha=0.5) 
ax.set_xlim(-0.1,0.1)
ax.set_ylim(-0.1,0.1)

plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_yellow.pdf", transparent=True, bbox_inches='tight', dpi=400)
plt.savefig("C:/Users/Bauernfe/switchdrive/Institution/Projects/Longhorns/Sternotomini/S_variabilis/SAXS/Svariabilis_2D_yellow", transparent=True, bbox_inches='tight', dpi=400)


plt.show()
plt.close()

# =============================================================================
# for frame in range(0,scattering_data.shape[0]):
#     #Z = scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     Z=scattering_data[frame][y_center-cut_off_pixels:y_center+cut_off_pixels,x_center-cut_off_pixels:x_center+cut_off_pixels]  
#     fig=plt.plot(figsize=(6.4, 6), dpi=400)
#     plt.pcolormesh(X, Y, np.log(Z),cmap="viridis", edgecolors="face") 
#     #plt.scatter(x_center, y_center, color="red")
#     plt.gca().set_aspect('equal', adjustable='box')
#     #plt.axis('equal')
#     plt.title("Frame nr "+str( frame+1))
#     plt.xlabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.ylabel(r"$\mathdefault{q \: (nm^{-1})}$")
#     plt.show()
#     plt.close()
# =============================================================================