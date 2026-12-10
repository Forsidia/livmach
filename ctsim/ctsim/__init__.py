"""ctsim - synthetic CT generation: fast GPU/CPU simulator (fastct) or XCIST (gecatsim).

Modules
-------
phantom     VoxelPhantom: XCIST voxelized-phantom container (read / write / edit)
anomalies   insert lesions / implants / removals into a baseline phantom
build_thorax   build the thorax baseline from the official XCIST XCAT-derived chest phantom
build_dental   build the dental baseline from a clinical CT (HU -> material volume fractions)
fastct      fast backend: polychromatic slice-wise simulation + FBP on the GPU (CuPy) / CPU (Numba)
xray        X-ray physics tables without XCIST: materials, attenuation, spectra, bowtie (data/, from XCIST)
xcist_sim   run XCIST projection simulation + XCIST FDK reconstruction (step-and-shoot axial)
calibration water-phantom HU calibration with the same XCIST protocol
dicom_export   write a CT Image Storage DICOM series with pydicom
validate    automated checks of the output volume and DICOM series

All volumes in this package are numpy arrays indexed [z, y, x] in a patient
coordinate frame identical to DICOM LPS for a head-first-supine patient:
    +x -> patient Left, +y -> Posterior, +z -> Superior.
Voxel (k, j, i) has its centre at
    x = (i - (nx-1)/2) * dx,  y = (j - (ny-1)/2) * dy,  z = (k - (nz-1)/2) * dz
relative to the phantom centre, which XCIST places at the scanner isocentre
(when phantom.centerOffset = [0, 0, 0]).
"""
