# Version 1.5 #

## DataLab Version 1.5.0 ##

### Requirements ###

* **DataLab-Platform**:
  * Sigima ≥ 1.5.0 is required: it reads NIfTI images and selects the images to read in multi-image files.
* **Third-party**:
  * NiBabel ≥ 5.3 is an optional dependency, installed with the new `neuroimaging` extra (`pip install datalab-platform[neuroimaging]`) and included in the standalone version: it is required to open NIfTI images.

### ✨ New Features ###

* **Plugin creation**: **Plugins > New plugin...** creates a single-file plugin, loads it without restarting or reloading other plugins, and opens its file. Loading and opening the file can be disabled in the assistant. Each action can now use its own parameter set, and several actions can share one.
* **Image contrast**: the contrast panel can now create an image from the histogram bounds without re-entering them in a processing dialog. The bounds apply to every selected real-valued image; source pixels stay unchanged and the bounds remain editable on each result (part of [Issue #370](https://github.com/DataLab-Platform/DataLab/issues/370)).
* **NIfTI images**: **File > Open** of the Image panel now opens NIfTI images (`.nii` and `.nii.gz`), e.g. from medical imaging or neuroimaging, when NiBabel is installed. A 2D image opens directly. For a 3D volume, the image selection dialog of multi-image files (see below) proposes the central slice by default. Pixel values, sizes and units are those of the file, and its header information is kept in the `nifti` metadata of each image. Opening a NIfTI file does not de-identify it (closes [Issue #590](https://github.com/DataLab-Platform/DataLab/issues/590)).
* **Multi-image files**: opening a file holding several images (slices of a NIfTI volume, pages of a TIFF stack, frames of an Andor SIF file or of other multi-frame formats) now shows a dialog describing the file and selecting the range of images to open, with their indicative memory size (all the images by default, except for NIfTI volumes). NIfTI, TIFF and SIF files decode only the selected images, as do SPE files and compatible GEL, NDPI and REC files when their imageio reader supports it. If a file must first be decoded in full, the dialog indicates the temporary size of its pixel data; only the selected images are kept afterward. When several such files are opened at once, each one has its own dialog, and canceling a selection skips its file. The images of a multi-image file are gathered in a group named after the file, unless the new **Group the images of multi-image files** I/O setting is disabled, and each image keeps its index in the file in its `stack` metadata. Replaying an import from the history opens the same images without asking again, and the remote control API opens them without any dialog: the selected images with an `ImageStackImportParam` parameter, all the images otherwise.
* **Opening files**: canceling the reading of a file now also skips the remaining files of the selection, instead of reading them one after the other; the images already read are kept.
