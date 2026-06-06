#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon 2026-04-08

@author: Marcin Kociołek

"""
import sys
import os
import numpy as np
import cv2
from DisplayLib import ShowInRange, GetNormalizationRange
#=============================================================================
# #               local run params
# #=============================================================================
InputFolderPath =  '/mnt/c/Data/Models/SN01tr3'
OutputFolderPath = '/mnt/c/Data/Models/SN01tr3/CascadesSiB'
FileName = 'SN01tr3SiB.h5'
imVerbose = True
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
import cv2
import numpy as np
try:
    import tensorflow as tf
except ImportError as e:
    print("ERROR: TensorFlow not available")
    raise e

def fncCascadeImpulseResponse(FilterList, biasList, verbose=False):
    """
    Impulse response without padding (explicit full support size).
    Returns: (ImOut, biasEff)
    """

    if len(FilterList) == 0:
        raise ValueError("ERROR: Empty FilterList")

    if len(FilterList) != len(biasList):
        raise ValueError("ERROR: FilterList and biasList size mismatch")

    # --- compute total size
    totalMaxY = 1
    totalMaxX = 1

    for Kernel in FilterList:

        if Kernel.ndim != 2:
            raise ValueError(f"ERROR: Expected 2D filter, got {Kernel.shape}")

        kernelMaxY, kernelMaxX = Kernel.shape

        totalMaxY += (kernelMaxY - 1) * 2
        totalMaxX += (kernelMaxX - 1) * 2

    # margin for bias extraction
    totalMaxY += 2
    totalMaxX += 2

    # --- create centered impulse
    ImOut = np.zeros((totalMaxY, totalMaxX), dtype=np.float32)

    centerY = totalMaxY // 2
    centerX = totalMaxX // 2

    ImOut[centerY, centerX] = 1.0
    ImOut = ImOut.reshape(1, totalMaxY, totalMaxX, 1)  # (N,H,W,C)
    if verbose:
        print(f"Initialized ImOut: {ImOut.shape}")

    # --- cascade (with bias!)
    for i, (Kernel, bias) in enumerate(zip(FilterList, biasList)):
        Kernel = Kernel.reshape(Kernel.shape[0], Kernel.shape[1], 1, 1)  # (H,W,InCh=1,OutCh=1)
        #ImOut = cv2.filter2D(ImOut, -1, Kernel, borderType=cv2.BORDER_ISOLATED)
        ImOut = tf.nn.conv2d(ImOut,Kernel,strides=1,padding='VALID').numpy()
        ImOut += bias

        if verbose:
            print(f"Layer {i}: Kernel={Kernel.shape}")
    ImOut = ImOut[0, :, :, 0]  # (H,W)
    # --- extract bias from border
    biasEff = float(ImOut[0, 0])

    # --- remove bias
    ImOut = ImOut - biasEff
    ImOut = ImOut[1:-1, 1:-1]  # remove margin for bias extraction
    return ImOut, biasEff

# #=============================================================================
import cv2
import numpy as np

def fncFiltersToGrid(ImageList, gridMaxX, scale=4, gap=2, verbose=False):
    """
    Creates grid image from list of filters.
    """

    if len(ImageList) == 0:
        raise ValueError("ERROR: Empty ImageList")

    nImages = len(ImageList)
    gridMaxY = nImages // gridMaxX

    # --- get base size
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

        if scale != 1:
            ImScaled = cv2.resize(ImIn, (scaledMaxX, scaledMaxY),
                                    interpolation=cv2.INTER_NEAREST)
        else:
            ImScaled = ImIn

        startY = imY * (scaledMaxY + gap)
        startX = imX * (scaledMaxX + gap)

        ImOut[startY:startY+scaledMaxY,
                startX:startX+scaledMaxX] = ImScaled



    if verbose:
        print(f"Grid created: {ImOut.shape}")

    return ImOut
# #=============================================================================


# #=============================================================================
# #=============================================================================
import numpy as np

def directionality_histogram_imagej_fft(im, n_bins=180):
    """
    Faithful reproduction of ImageJ Directionality plugin (FFT method)
    Returns:
        hist (np.array) - normalized histogram
        angles (np.array) - bin centers [-90,90)
    """

    if im.ndim != 2:
        raise ValueError("Image must be 2D")

    # --- 1. Hanning window (ImageJ does this)
    win_y = np.hanning(im.shape[0])
    win_x = np.hanning(im.shape[1])
    window = np.outer(win_y, win_x)
    im_w = im * window

    # --- 2. FFT
    F = np.fft.fft2(im_w)
    F = np.fft.fftshift(F)

    power = np.abs(F) ** 2

    h, w = power.shape
    cy = h // 2
    cx = w // 2

    hist = np.zeros(n_bins, dtype=np.float64)

    # --- 3. iterate HALF-PLANE ONLY (critical, matches ImageJ)
    for y in range(h):
        dy = cy - y

        for x in range(w):
            dx = x - cx

            # skip redundant symmetric half
            if dy < 0 or (dy == 0 and dx < 0):
                continue

            r2 = dx*dx + dy*dy

            # skip DC and very low frequencies
            if r2 <= 4:
                continue

            # --- angle EXACT like ImageJ
            
            #dy = centerY - y     # ✅ zamiast y - centerY
            #dx = x - centerX

            angle = np.arctan2(dy, dx)

            angle_deg = np.degrees(angle)
            angle_deg -= 90.0

            # map to [-90, 90)
            if angle_deg < -90:
                angle_deg += 180
            elif angle_deg >= 90:
                angle_deg -= 180

            # --- bin position
            bin_pos = (angle_deg + 90.0) * n_bins / 180.0

            b0 = int(np.floor(bin_pos)) % n_bins
            b1 = (b0 + 1) % n_bins
            frac = bin_pos - np.floor(bin_pos)

            
            r = np.sqrt(r2)
            val = power[y, x] / r


            # --- distribute like ImageJ (linear interpolation)
            hist[b0] += val * (1.0 - frac)
            hist[b1] += val * frac

    # --- 4. normalize (ImageJ style)
    s = np.sum(hist)
    if s > 0:
        hist /= s

    # bin centers
    angles = np.linspace(-90, 90, n_bins, endpoint=False)
    
    hist = np.convolve(hist, [0.25, 0.5, 0.25], mode='same')
    
    return hist, angles
# #=============================================================================
# #=============================================================================
# #=============================================================================
# #=============================================================================

# #=============================================================================
import numpy as np

def fncFilterFrequencyMetrics(ImIn, verbose=False):
    """
    Computes basic frequency metrics:
        fMean  - mean frequency
        hpRatio - high-pass ratio
    """

    if ImIn is None:
        raise ValueError("ERROR: ImIn is None")

    if ImIn.ndim != 2:
        raise ValueError(f"ERROR: Expected 2D image, got {ImIn.shape}")

    # --- remove DC
    ImProc = ImIn.astype(np.float32)
    ImProc -= np.mean(ImProc)

    # --- FFT
    F = np.fft.fft2(ImProc)
    F = np.fft.fftshift(F)

    ImMag = np.abs(F) ** 2

    maxY, maxX = ImMag.shape
    centerY = maxY // 2
    centerX = maxX // 2

    rMax = min(centerY, centerX)
    r0 = 0.5 * rMax   # threshold low/high

    sumWeight = 0.0
    sumFreq = 0.0
    sumLow = 0.0
    sumHigh = 0.0

    for y in range(maxY):
        for x in range(maxX):

            dy = y - centerY
            dx = x - centerX
            r = np.sqrt(dx*dx + dy*dy)

            val = ImMag[y, x]

            # --- mean frequency
            sumWeight += val
            sumFreq += val * r

            # --- HP ratio
            if r < r0:
                sumLow += val
            else:
                sumHigh += val

    if sumWeight == 0:
        fMean = 0.0
    else:
        fMean = sumFreq / sumWeight

    if sumLow == 0:
        hpRatio = np.inf
    else:
        hpRatio = sumHigh / sumLow

    if verbose:
        print(f"fMean    = {fMean:.6f}")
        print(f"hpRatio  = {hpRatio:.6f}")

    return fMean, hpRatio

# #=============================================================================
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

def fncSaveDirectionalityReport3(ImIn, Hist, BinAngleList,
                               OutputFolderPath,
                               FileName,
                               scale=4,
                               histMin=0.0,
                               histMax=0.2,
                               verbose=False):
    """
    Saves combined report:
    - image
    - histogram (bar)
    - polar histogram (180→360 duplicated)
    """

    if ImIn is None:
        raise ValueError("ERROR: ImIn is None")

    if Hist is None or BinAngleList is None:
        raise ValueError("ERROR: Histogram data missing")

    if not os.path.isdir(OutputFolderPath):
        raise FileNotFoundError(f"ERROR: Folder not found: {OutputFolderPath}")

    if ImIn.ndim != 2:
        raise ValueError("ERROR: Expected 2D image")

    # --- scale image
    imMaxY, imMaxX = ImIn.shape
    ImScaled = cv2.resize(ImIn,
                          (imMaxX * scale, imMaxY * scale),
                          interpolation=cv2.INTER_NEAREST)

    # --- 180 → 360 duplication
    Angle180 = BinAngleList + 90.0
    Angle360 = np.concatenate([Angle180, Angle180 + 180.0])
    Hist360 = np.concatenate([Hist, Hist])

    AngleRad = np.deg2rad(Angle360- 90.0)

    # close curve
    AngleRad = np.append(AngleRad, AngleRad[0])
    Hist360 = np.append(Hist360, Hist360[0])

    # --- histogram bar width
    binWidth = BinAngleList[1] - BinAngleList[0] -1

    # --- plot
    Fig = plt.figure(figsize=(12, 4))
    gs = Fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 0.8])
    
    Ax0 = Fig.add_subplot(gs[0])
    Ax1 = Fig.add_subplot(gs[1])
    Ax2 = Fig.add_subplot(gs[2], polar=True)

    # --- image
    Ax0 = plt.subplot(1, 3, 1)
    Ax0.imshow(ImScaled, cmap='gray')
    Ax0.set_title(FileName[:-4])
    Ax0.axis('off')

    # --- bar histogram
    
    
    
    Ax1 = plt.subplot(1, 3, 2)
    Ax1.bar(BinAngleList, Hist,
            width=binWidth,
            align='edge')
    Ax1.set_xlim(90, -90)
    Ax1.set_ylim(histMin, histMax)
    Ax1.set_title("Histogram")
    Ax1.set_xlabel("Angle [deg]")
    Ax1.set_ylabel("Value")

    # --- polar histogram
    Ax2 = plt.subplot(1, 3, 3, polar=True)
    Ax2.plot(AngleRad, Hist360)
    Ax2.fill(AngleRad, Hist360, alpha=0.3)
    Ax2.set_ylim(histMin, histMax)


    tickList = np.linspace(histMin, histMax, 4)
    Ax2.set_yticks(tickList)
    Ax2.set_yticklabels([f"{v:.3f}" for v in tickList])


    Ax2.set_theta_zero_location("E")
    Ax2.set_theta_direction(1)
    Ax2.set_title("Polar (duplicated)")

    plt.tight_layout()

    # --- save
    FilePath = os.path.join(OutputFolderPath, FileName)
    plt.savefig(FilePath, dpi=150)

    if verbose:
        print(f"Saved report: {FilePath}")

    # --- no display (as requested)
    # plt.show()

    plt.close(Fig)

    if verbose:
        print("Report generation complete")
# #=============================================================================
def fncSaveDirectionalityReport2(ImIn, Hist, BinAngleList,
                               OutputFolderPath,
                               FileName,
                               scale=4,
                               histMin=0.0,
                               histMax=0.2,
                               verbose=False):
    """
    Saves combined report:
    - image
    - histogram (bar)
    - polar histogram (180→360 duplicated)
    """

    if ImIn is None:
        raise ValueError("ERROR: ImIn is None")

    if Hist is None or BinAngleList is None:
        raise ValueError("ERROR: Histogram data missing")

    if not os.path.isdir(OutputFolderPath):
        raise FileNotFoundError(f"ERROR: Folder not found: {OutputFolderPath}")

    if ImIn.ndim != 2:
        raise ValueError("ERROR: Expected 2D image")

    # --- scale image
    imMaxY, imMaxX = ImIn.shape
    ImScaled = cv2.resize(ImIn,
                          (imMaxX * scale, imMaxY * scale),
                          interpolation=cv2.INTER_NEAREST)

    # --- 180 → 360 duplication
    Angle180 = BinAngleList + 90.0
    Angle360 = np.concatenate([Angle180, Angle180 + 180.0])
    Hist360 = np.concatenate([Hist, Hist])

    AngleRad = np.deg2rad(Angle360- 90.0)

    # close curve
    AngleRad = np.append(AngleRad, AngleRad[0])
    Hist360 = np.append(Hist360, Hist360[0])

    # --- histogram bar width
    binWidth = BinAngleList[1] - BinAngleList[0] -1

    # --- plot
    Fig = plt.figure(figsize=(8, 4))
    gs = Fig.add_gridspec(1, 2, width_ratios=[1.2, 0.8])
    
    Ax0 = Fig.add_subplot(gs[0])
    Ax1 = Fig.add_subplot(gs[1], polar=True)

    # --- image
    Ax0 = plt.subplot(1, 2, 1)
    Ax0.imshow(ImScaled, cmap='gray')
    Ax0.set_title("Impulse Response")
    #Ax0.set_title(FileName[:-4])
    Ax0.axis('off')

    # --- polar histogram
    Ax1 = plt.subplot(1, 2, 2, polar=True)
    Ax1.plot(AngleRad, Hist360)
    Ax1.fill(AngleRad, Hist360, alpha=0.3)
    Ax1.set_ylim(histMin, histMax)


    tickList = np.linspace(histMin, histMax, 4)
    Ax1.set_yticks(tickList)
    Ax1.set_yticklabels([f"{v:.3f}" for v in tickList])


    Ax1.set_theta_zero_location("E")
    Ax1.set_theta_direction(1)
    Ax1.set_title("Direcional histogram")

    plt.tight_layout()

    # --- save
    FilePath = os.path.join(OutputFolderPath, FileName)
    plt.savefig(FilePath, dpi=150)

    if verbose:
        print(f"Saved report: {FilePath}")

    # --- no display (as requested)
    # plt.show()

    plt.close(Fig)

    if verbose:
        print("Report generation complete")
# #=============================================================================
import csv

def fncSaveDenseLayerToCsv(WeightMatrix, BiasVector, FilePath, verbose=False):
    """
    Saves Dense layer to CSV using csv module:
    - weights matrix
    - empty line
    - bias vector
    """

    if WeightMatrix is None:
        raise ValueError("ERROR: WeightMatrix is None")

    if BiasVector is None:
        raise ValueError("ERROR: BiasVector is None")

    if WeightMatrix.ndim != 2:
        raise ValueError(f"ERROR: Expected 2D WeightMatrix, got {WeightMatrix.shape}")

    if BiasVector.ndim != 1:
        raise ValueError(f"ERROR: Expected 1D BiasVector, got {BiasVector.shape}")

    with open(FilePath, "w", newline="") as File:

        Writer = csv.writer(File)

        # --- weights
        for row in WeightMatrix:
            Writer.writerow([f"{val:.9f}" for val in row])

        # --- empty line
        Writer.writerow([])

        # --- bias
        Writer.writerow([f"{val:.9f}" for val in BiasVector])

    if verbose:
        print(f"Dense layer saved to: {FilePath}")
# #=============================================================================
import csv

def fncSaveCascadeMetricsToCsv(CascadeResponseList, FilePath, verbose=False):

    with open(FilePath, "w", newline="") as File:

        Writer = csv.writer(File)

        # nagłówek (opcjonalny)
        Writer.writerow(["Index", "fMean", "hpRatio"])

        for d in range(180):

            fMean2, hpRatio = fncFilterFrequencyMetrics(
                CascadeResponseList[d],
                verbose=False
            )

            Writer.writerow([d,
                             f"{fMean2:.4f}",
                             f"{hpRatio:.4f}"])

    if verbose:
        print(f"Saved metrics to: {FilePath}")

# #=============================================================================
# #=============================================================================
# #               code
# #=============================================================================
FilterLayerList, BiasLayerList, DenseLayerList = fncLoadConvFiltersFromH5(os.path.join(InputFolderPath, FileName), verbose=True)
CascadeResponseNormList = []
CascadeResponseList = []
CascadeParamsList = []
for iFilter in range(180):
    CascadeFileterList = []
    CascadeBiasList = []
    
    for iLayer in range(len(FilterLayerList)):
        CascadeFileterList.append(FilterLayerList[iLayer][iFilter])
        CascadeBiasList.append(BiasLayerList[iLayer][iFilter])
    CascadeResponse, biasEff = fncCascadeImpulseResponse(CascadeFileterList, CascadeBiasList, verbose=False)
    minFilter, maxFilter = GetNormalizationRange(CascadeResponse)
    CascadeParamsList.append((minFilter, maxFilter, biasEff))
    #print(f"Cascade {iFilter:03d}: biasEff={biasEff:.4f}, min={minFilter:.4f}, max={maxFilter:.4f}")
    
    CascadeResponseNorm = ShowInRange(CascadeResponse, minFilter, maxFilter, color=False, verbose=False)
    #cv2.imwrite(os.path.join(OutputFolderPath, f"CascadeResponse_{iFilter:03d}.png"), CascadeResponseNorm)
    CascadeResponseNormList.append(CascadeResponseNorm)
    CascadeResponseList.append(CascadeResponse)
CascadeGrid = fncFiltersToGrid(CascadeResponseNormList, gridMaxX=18, scale=4, gap=2, verbose=True)
cv2.imwrite(os.path.join(OutputFolderPath, f"CascadeGrid.png"), CascadeGrid)

for d in range(180):
    hist, binAngles = directionality_histogram_imagej_fft(CascadeResponseList[d], n_bins=60)
    fncSaveDirectionalityReport2(CascadeResponseNormList[d], hist, binAngles,
                               OutputFolderPath=OutputFolderPath,
                               FileName="Cascade Response "+ str(d) + ".png",
                               scale=4, histMin=0.0, histMax=0.2, verbose=True)

fncSaveCascadeMetricsToCsv(CascadeResponseList, os.path.join(OutputFolderPath, "CascadeMetrics.csv"), verbose=True)

# for d in range(180):
#     fmean2, hpRatio = fncFilterFrequencyMetrics(CascadeResponseList[d], verbose=False)
#     print(f"{d:03d} {fmean2:.4f} {hpRatio:.4f}")

fncSaveDenseLayerToCsv(DenseLayerList[0][0], DenseLayerList[0][1], os.path.join(OutputFolderPath, "DenseLayer.csv"), verbose=True)

FilePath = os.path.join(OutputFolderPath, "layerMinMaxBias.csv")
with open(FilePath, "w", newline="") as File:

        Writer = csv.writer(File)

        # --- weights
        for row in CascadeParamsList:
            Writer.writerow([f"{val:.9f}" for val in row])



