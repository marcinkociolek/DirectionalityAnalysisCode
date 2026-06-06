#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2026-05-29
TnProcess - cascade response analysis for Conv2D filters from H5 model.
@author: Marcin Kociołek

"""
import csv
import csv
import sys
import os
import numpy as np
import cv2
from DisplayLib import ShowInRange, GetNormalizationRange
import pickle
#=============================================================================
# #               local run params
# #=============================================================================
InputFolderPath =  '/mnt/c/Data/Models/GN04tr3'
OutputFolderPath = '/mnt/c/Data/Models/GN04tr3/FilteredByCascade'
PickleFolderPath = '/mnt/c/Data/Pickle/PickleSet'
ModelFileName = 'GN04tr3geB.h5'
imVerbose = True
PickleFileName = 'PiclkeP3P08W04.pickle'

# #=============================================================================
# #               external run params
# #=============================================================================
# #=============================================================================
# #               constants
# #=============================================================================
# #=============================================================================
# #               functions
# #=============================================================================
def fncLoadConvFiltersFromH5(FilePath, verbose=False):
    """
    Loads Conv2D filters + biases and Dense layers from H5 model.
    Returns:
        FilterLayerList
        BiasLayerList
        DenseLayerList
    """

    try:
        import tensorflow as tf
    except ImportError as e:
        print("ERROR: TensorFlow not available")
        raise e

    if not os.path.isfile(FilePath):
        raise FileNotFoundError(f"ERROR: File not found: {FilePath}")

    if verbose:
        print(f"Opening model file: {FilePath}")

    Model = tf.keras.models.load_model(FilePath, compile=False)

    FilterLayerList = []
    BiasLayerList = []
    DenseLayerList = []

    for Layer in Model.layers:

        # --- Conv layers ---
        if isinstance(Layer, tf.keras.layers.Conv2D):

            WeightsList = Layer.get_weights()
            if len(WeightsList) == 0:
                continue

            KernelTensor = WeightsList[0]   # (H,W,InCh,OutCh)
            BiasVector = WeightsList[1] if len(WeightsList) > 1 else None

            if verbose:
                print(f"Conv: {Layer.name}, kernel={KernelTensor.shape}")

            FilterMatrixList = []
            BiasList = []

            kernelMaxY, kernelMaxX, inCh, outCh = KernelTensor.shape

            for i in range(outCh):

                Kernel = KernelTensor[:, :, :, i]

                if Kernel.ndim == 3:
                    # zakładamy 1 kanał → bierzemy bez zmian lub squeeze
                    Kernel = np.squeeze(Kernel)

                if Kernel.ndim != 2:
                    raise ValueError(f"ERROR: Unsupported Kernel shape {Kernel.shape}")

                FilterMatrixList.append(np.array(Kernel))

                if BiasVector is not None:
                    BiasList.append(float(BiasVector[i]))
                else:
                    BiasList.append(0.0)

            FilterLayerList.append(FilterMatrixList)
            BiasLayerList.append(BiasList)

        # --- Dense layers ---
        elif isinstance(Layer, tf.keras.layers.Dense):

            WeightsList = Layer.get_weights()
            if len(WeightsList) == 0:
                continue

            WeightMatrix = WeightsList[0]   # (In, Out)
            BiasVector = WeightsList[1] if len(WeightsList) > 1 else None

            if verbose:
                print(f"Dense: {Layer.name}, weights={WeightMatrix.shape}")

            DenseLayerList.append((WeightMatrix.copy(),
                                   BiasVector.copy() if BiasVector is not None else None))

    if verbose:
        print(f"Conv layers: {len(FilterLayerList)}")
        print(f"Dense layers: {len(DenseLayerList)}")

    return FilterLayerList, BiasLayerList, DenseLayerList

# #=============================================================================
import numpy as np
import tensorflow as tf

def fncCascadeForward(ImIn, FilterList, biasList, verbose=False):
    """
    Applies cascade of filters to input image (no padding, VALID mode)

    Input:
        ImIn        - 2D np.array
        FilterList  - list of 2D kernels
        biasList    - list of scalar biases

    Returns:
        ImOut       - output image
    """

    if ImIn is None:
        raise ValueError("ERROR: ImIn is None")

    if len(FilterList) == 0:
        raise ValueError("ERROR: Empty FilterList")

    if len(FilterList) != len(biasList):
        raise ValueError("ERROR: FilterList and biasList mismatch")

    if ImIn.ndim != 2:
        raise ValueError(f"ERROR: Expected 2D image, got {ImIn.shape}")

    # --- convert to float
    ImOut = ImIn.astype(np.float32)

    # --- reshape to TF format (N,H,W,C)
    ImOut = ImOut[np.newaxis, :, :, np.newaxis]

    if verbose:
        print(f"Input shape (TF): {ImOut.shape}")

    # --- cascade
    for i, (Kernel, bias) in enumerate(zip(FilterList, biasList)):

        if Kernel.ndim != 2:
            raise ValueError(f"ERROR: Expected 2D kernel, got {Kernel.shape}")

        # reshape kernel to TF format
        KernelTF = Kernel.reshape(Kernel.shape[0], Kernel.shape[1], 1, 1)

        # conv (VALID = no padding)
        ImOut = tf.nn.conv2d(ImOut, KernelTF, strides=1, padding='VALID')

        # add bias
        ImOut = ImOut + bias

        # convert back to numpy
        ImOut = ImOut.numpy()

        if verbose:
            print(f"Layer {i}: output shape {ImOut.shape}")

    # --- back to 2D
    ImOut = ImOut[0, :, :, 0]

    return ImOut

# #=============================================================================

import matplotlib.pyplot as plt
import numpy as np

def fncShowFourImages(Im0, Im1, Im2, Im3, verbose=False):
    """
    Shows 4 grayscale images horizontally
    """

    for i, Im in enumerate([Im0, Im1, Im2, Im3]):
        if Im is None:
            raise ValueError(f"ERROR: Image {i} is None")
        if Im.ndim != 2:
            raise ValueError(f"ERROR: Image {i} is not 2D")

    Fig, AxList = plt.subplots(1, 4, figsize=(12, 3))

    AxList[0].imshow(Im0, cmap='gray')
    AxList[1].imshow(Im1, cmap='gray')
    AxList[2].imshow(Im2, cmap='gray')
    AxList[3].imshow(Im3, cmap='gray')

    for ax in AxList:
        ax.axis('off')

    plt.tight_layout()
    plt.show()

    if verbose:
        print("Displayed 4 images")

# #=============================================================================
def fncImagesToGrid(ImageList, gridMaxX = 20 , scale=1, gap=2, verbose=False):
    """
    Creates grid image from list of images.
    """

    if ImageList is None or len(ImageList) == 0:
        raise ValueError("ERROR: Empty ImageList")

    nImages = len(ImageList)

    gridMaxY = nImages // gridMaxX

    # --- get reference size
    ImRef = ImageList[0]

    if ImRef.ndim != 2:
        raise ValueError("ERROR: Expected 2D images")

    imMaxY, imMaxX = ImRef.shape

    scaledMaxY = imMaxY * scale
    scaledMaxX = imMaxX * scale

    # --- output size
    outMaxY = gridMaxY * scaledMaxY + (gridMaxY - 1) * gap
    outMaxX = gridMaxX * scaledMaxX + (gridMaxX - 1) * gap

    ImOut = np.zeros((outMaxY, outMaxX), dtype=np.uint8)

    # --- fill grid
    for i in range(nImages):

        imX = i % gridMaxX
        imY = i // gridMaxX

        ImIn = ImageList[i]

       
        if ImIn.ndim != 2:
            raise ValueError(f"ERROR: Image {i} is not 2D")

        imMin, imMax = GetNormalizationRange(ImIn)
        print(f"Image {i}: min={imMin:.4f}, max={imMax:.4f}")
        ImNorm = ShowInRange(ImIn, minIm=imMin, maxIm=imMax, color=False, verbose=False)
        # --- scale
        if scale != 1:
            ImScaled = cv2.resize(
                ImNorm,
                (scaledMaxX, scaledMaxY),
                interpolation=cv2.INTER_NEAREST
            )
        else:
            ImScaled = ImNorm.astype(np.uint8)

        startY = imY * (scaledMaxY + gap)
        startX = imX * (scaledMaxX + gap)

        ImOut[startY:startY + scaledMaxY,
              startX:startX + scaledMaxX] = ImScaled

    if verbose:
        print(f"Grid created: {ImOut.shape}")

    return ImOut

# #=============================================================================

import numpy as np
import tensorflow as tf

def fncApplyGELU(ImIn, verbose=False):
    """
    Applies GELU activation (TensorFlow) to input image.
    """

    if ImIn is None:
        raise ValueError("ERROR: ImIn is None")

    if ImIn.ndim != 2:
        raise ValueError(f"ERROR: Expected 2D image, got {ImIn.shape}")

    # --- convert to float32
    ImOut = ImIn.astype(np.float32)

    # --- reshape to TF format (N,H,W,C)
    ImOut = ImOut[np.newaxis, :, :, np.newaxis]

    # --- apply GELU
    ImOut = tf.nn.gelu(ImOut)

    # --- back to numpy
    ImOut = ImOut.numpy()

    # --- back to 2D
    ImOut = ImOut[0, :, :, 0]

    if verbose:
        print(f"GELU applied: {ImOut.shape}")

    return ImOut
# #=============================================================================
import numpy as np
import cv2

def fncNonNormalizedImagesToGrid(ImageList, gridMaxX=20, scale=1, gap=2, verbose=False):
    """
    Creates grid image from list of images.
    Output is float32 and NOT normalized.
    """

    if ImageList is None or len(ImageList) == 0:
        raise ValueError("ERROR: Empty ImageList")

    nImages = len(ImageList)
    gridMaxY = int(np.ceil(nImages / gridMaxX))

    # --- get reference size
    ImRef = ImageList[0]

    if ImRef.ndim != 2:
        raise ValueError("ERROR: Expected 2D images")

    imMaxY, imMaxX = ImRef.shape

    scaledMaxY = int(imMaxY * scale)
    scaledMaxX = int(imMaxX * scale)

    # --- output size
    outMaxY = gridMaxY * scaledMaxY + (gridMaxY - 1) * gap
    outMaxX = gridMaxX * scaledMaxX + (gridMaxX - 1) * gap

    # ✅ FLOAT32 output
    ImOut = np.zeros((outMaxY, outMaxX), dtype=np.float32)

    # --- fill grid
    for i in range(nImages):

        imX = i % gridMaxX
        imY = i // gridMaxX

        ImIn = ImageList[i]

        if ImIn.ndim != 2:
            raise ValueError(f"ERROR: Image {i} is not 2D")

        # ✅ ensure float32
        ImIn = ImIn.astype(np.float32)

        # --- scale (BEZ zmiany zakresu wartości!)
        if scale != 1:
            ImScaled = cv2.resize(
                ImIn,
                (scaledMaxX, scaledMaxY),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.float32)
        else:
            ImScaled = ImIn

        startY = imY * (scaledMaxY + gap)
        startX = imX * (scaledMaxX + gap)

        ImOut[startY:startY + scaledMaxY,
              startX:startX + scaledMaxX] = ImScaled

    if verbose:
        print(f"Grid created: {ImOut.shape}, dtype={ImOut.dtype}")

    return ImOut

# #=============================================================================
import numpy as np

def fncGetMaxValues(ImageList):
    """
    Takes a list of images and returns a list of maximum values.
    """

    if ImageList is None or len(ImageList) == 0:
        raise ValueError("ERROR: Empty ImageList")

    max_values = []

    for i, Im in enumerate(ImageList):

        if Im.ndim != 2:
            raise ValueError(f"ERROR: Image {i} is not 2D")

        max_val = np.max(Im)
        max_values.append(float(max_val))  # zawsze jako float

    return max_values
# #=============================================================================
# #=============================================================================
# #=============================================================================
# #=============================================================================
# #               code
# #=============================================================================

with open(os.path.join(PickleFolderPath, PickleFileName), 'rb') as PickleFile:
    Pickle = pickle.load(PickleFile)
    FilterLayerList, BiasLayerList, DenseLayerList = fncLoadConvFiltersFromH5(os.path.join(InputFolderPath, ModelFileName), verbose=True)

    iTileSizeMax = len(Pickle[0])
    print(f"Loaded Pickle: {PickleFileName}, tiles: {iTileSizeMax}")

    imageDir = -20
    iFilter = 0
    
    
    ImageIndex = (imageDir + 90) * 15 + 0
    
    
    print(f"Showing image index: {ImageIndex} from direction {imageDir}")
    ImIn = Pickle[0][ImageIndex]

    
   
    
    
    ImOutList = []
    ImOutActivList = []
    maxImOutActivList = []
    ImFilteList = []

    for iFilter in range(len(FilterLayerList[0])):
        print(f"Filter {iFilter}:")
        CascadeFileterList = []
        CascadeBiasList = []
        for iLayer in range(len(FilterLayerList)):
            CascadeFileterList.append(FilterLayerList[iLayer][iFilter])
            CascadeBiasList.append(BiasLayerList[iLayer][iFilter])
        ImOut =fncCascadeForward(ImIn, CascadeFileterList, CascadeBiasList, verbose=True)
        ImOutList.append(ImOut)

        ImOutActiv = fncApplyGELU(ImOut, verbose=True)
        ImOutActivList.append(ImOutActiv)
        maxImOutActiv = np.max(ImOutActiv)
        maxImOutActivList.append(maxImOutActiv)

        ImResp = np.zeros((33,33), dtype=np.float32)
        ImResp[15, 15] = 1.0
        ImFilteList.append(fncCascadeForward(ImResp, CascadeFileterList, CascadeBiasList, verbose=True))
    
    # fncShowFourImages(ImIn, ImOutList[0], ImOutList[1], ImOutList[2], verbose=True)
    ImGrid = fncImagesToGrid(ImOutList, gridMaxX=10, scale=1, gap=2, verbose=True)
    cv2.imwrite(os.path.join(OutputFolderPath, f"Grid_{imageDir:03d}.png"), ImGrid)
    FilterGrid = fncImagesToGrid(ImFilteList, gridMaxX=10, scale=4, gap=2, verbose=True)
    cv2.imwrite(os.path.join(OutputFolderPath, f"FilterGrid.png"), FilterGrid)

    ImGridNonNorm = fncNonNormalizedImagesToGrid(ImOutList, gridMaxX=10, scale=1, gap=2, verbose=True)
    cv2.imwrite(os.path.join(OutputFolderPath, f"GridNonNorm_{imageDir:03d}.tiff"), ImGridNonNorm)
    ImGridNonNormActiv = fncNonNormalizedImagesToGrid(ImOutActivList, gridMaxX=10, scale=1, gap=2, verbose=True)
    cv2.imwrite(os.path.join(OutputFolderPath, f"GridNonNormActiv_{imageDir:03d}.tiff"), ImGridNonNormActiv)

    FilePath = os.path.join(OutputFolderPath, f"featuresOut_{imageDir:03d}.csv")
    with open(FilePath, "w", newline="") as File:

        Writer = csv.writer(File)
        for val in maxImOutActivList:
            Writer.writerow([f"{val:.9f}"])