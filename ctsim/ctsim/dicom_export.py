"""
Write a reconstructed, HU-calibrated volume as a multi-slice CT Image Storage
DICOM series with pydicom.

Geometry (one file per axial slice):
  ImageOrientationPatient = [1,0,0, 0,1,0]   rows run +x (Left), columns run +y (Posterior)
  PixelSpacing            = [row spacing (y), column spacing (x)]
  ImagePositionPatient    = LPS centre of the first transmitted pixel (row 0, col 0)
  slice k                 : IPP z = z_k (strictly increasing, uniform), InstanceNumber = k+1
  SliceThickness = SpacingBetweenSlices = slice interval (FDK point sampling, no slab averaging)

Pixel data: int16 (signed), stored = round(HU) + 1024, RescaleSlope 1,
RescaleIntercept -1024, so values up to +31743 HU (metal) are representable.

The series is explicitly marked as synthetic: ImageType DERIVED/SECONDARY,
patient name SYNTHETIC^..., descriptions and ImageComments say it is a
simulation and not for clinical use.
"""
import datetime
import os

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid

SYNTHETIC_NOTE = ("SYNTHETIC IMAGE - simulated with XCIST (gecatsim) from a computational phantom. "
                  "NOT a clinical acquisition. NOT FOR DIAGNOSTIC USE.")


def write_ct_series(hu, z_positions, pixel_spacing_xy, out_dir, meta, window=(40, 400)):
    """hu: float array [z, y, x]; z_positions: (nz,) mm; pixel_spacing_xy: (dx, dy) mm."""
    nz, ny, nx = hu.shape
    dx, dy = float(pixel_spacing_xy[0]), float(pixel_spacing_xy[1])
    z = np.asarray(z_positions, float)
    dzs = np.diff(z)
    if nz > 1 and not (np.all(dzs > 0) and np.allclose(dzs, dzs[0], atol=1e-4)):
        raise ValueError("z positions must be strictly increasing and uniform")
    dz = float(dzs[0]) if nz > 1 else float(meta.get("slice_thickness", 1.0))
    os.makedirs(out_dir, exist_ok=True)

    study_uid = meta.get("study_uid") or generate_uid()
    series_uid = generate_uid()
    for_uid = meta.get("frame_of_reference_uid") or generate_uid()
    now = datetime.datetime.now()
    date, time_ = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    x0 = -(nx - 1) / 2.0 * dx + float(meta.get("center_offset_x", 0.0))
    y0 = -(ny - 1) / 2.0 * dy + float(meta.get("center_offset_y", 0.0))

    stored = np.clip(np.round(hu) + 1024, -32768, 32767).astype(np.int16)
    files = []
    for k in range(nz):
        sop_uid = generate_uid()
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = CTImageStorage
        fm.MediaStorageSOPInstanceUID = sop_uid
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        fn = os.path.join(out_dir, f"CT_{k + 1:04d}.dcm")
        ds = FileDataset(fn, {}, file_meta=fm, preamble=b"\0" * 128)

        # Patient / study / series (synthetic identity, nothing real)
        ds.PatientName = meta.get("patient_name", "SYNTHETIC^PHANTOM")
        ds.PatientID = meta.get("patient_id", "SYNTH0001")
        ds.PatientBirthDate = ""
        ds.PatientSex = meta.get("patient_sex", "O")
        ds.PatientIdentityRemoved = "YES"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = sop_uid
        ds.SOPClassUID = CTImageStorage
        ds.StudyID = meta.get("study_id", "1")
        ds.AccessionNumber = ""
        ds.ReferringPhysicianName = ""
        ds.StudyDate = ds.SeriesDate = ds.ContentDate = ds.AcquisitionDate = date
        ds.StudyTime = ds.SeriesTime = ds.ContentTime = ds.AcquisitionTime = time_
        ds.StudyDescription = meta.get("study_description", "SYNTHETIC CT (XCIST simulation)")
        ds.SeriesDescription = meta.get("series_description", "SYNTHETIC CT")
        ds.SeriesNumber = int(meta.get("series_number", 1))
        ds.InstanceNumber = k + 1
        ds.AcquisitionNumber = 1
        ds.Modality = "CT"
        ds.BodyPartExamined = meta.get("body_part", "")
        ds.PatientPosition = "HFS"
        ds.Manufacturer = "ctsim / XCIST gecatsim (simulation)"
        ds.ManufacturerModelName = "XCIST virtual CT"
        ds.SoftwareVersions = meta.get("software_versions", "")
        ds.InstitutionName = "SYNTHETIC"
        ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.ImageComments = SYNTHETIC_NOTE + " " + meta.get("image_comments", "")
        ds.BurnedInAnnotation = "NO"
        ds.DerivationDescription = meta.get("derivation", "XCIST polychromatic projection simulation + FDK")

        # Acquisition / reconstruction description
        for tag, key in (("KVP", "kvp"), ("XRayTubeCurrent", "ma"), ("ExposureTime", "exposure_time_ms"),
                         ("Exposure", "mas"), ("ReconstructionDiameter", "recon_diameter"),
                         ("DataCollectionDiameter", "data_collection_diameter"),
                         ("DistanceSourceToDetector", "sdd"), ("DistanceSourceToPatient", "sid"),
                         ("SingleCollimationWidth", "single_collimation_width"),
                         ("TotalCollimationWidth", "total_collimation_width")):
            if key in meta:
                setattr(ds, tag, meta[key])
        if "kernel" in meta:
            ds.ConvolutionKernel = meta["kernel"]
        ds.RotationDirection = "CW"
        ds.ScanOptions = "AXIAL"

        # Geometry
        ds.FrameOfReferenceUID = for_uid
        ds.PositionReferenceIndicator = ""
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [round(x0, 6), round(y0, 6), round(float(z[k]), 6)]
        ds.SliceLocation = round(float(z[k]), 6)
        ds.PixelSpacing = [round(dy, 8), round(dx, 8)]
        ds.SliceThickness = round(dz, 6)
        ds.SpacingBetweenSlices = round(dz, 6)

        # Pixels
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows, ds.Columns = ny, nx
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = 1
        ds.RescaleType = "HU"
        ds.WindowCenter = window[0]
        ds.WindowWidth = window[1]
        ds.PixelData = stored[k].tobytes()

        ds.save_as(fn, enforce_file_format=True)
        files.append(fn)
    return {"files": files, "study_uid": study_uid, "series_uid": series_uid, "frame_of_reference_uid": for_uid,
            "origin_lps": [x0, y0, float(z[0])], "spacing_xyz": [dx, dy, dz], "shape_zyx": [nz, ny, nx]}
