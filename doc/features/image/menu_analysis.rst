.. _ima-menu-analysis:

Analysis features on Images
============================

This section describes the image analysis features available in DataLab.

.. seealso::

    :ref:`ima-menu-operations` for more information on operations that can be performed
    on images, or :ref:`ima-menu-processing` for information on processing features on
    images.

.. figure:: /images/shots/i_analysis.png

    Screenshot of the "Analysis" menu.

When the "Image Panel" is selected, the menus and toolbars are updated to
provide image-related actions.

The "Analysis" menu allows you to perform various computations on the current
image or group of images. It also allows you to compute statistics, to compute
the centroid, to detect peaks, to detect contours, and so on.

.. note::

    In DataLab vocabulary, an "analysis" is a feature that computes a scalar
    result from an image. This result is stored as metadata, and thus attached
    to image. This is different from a "processing" which creates a new image
    from an existing one. The "Histogram", "Intensity profiles" and projection
    features are exceptions: they create new signals from each selected image.

Statistics
^^^^^^^^^^

Compute statistics on selected image and show a summary table.

.. figure:: /images/shots/i_stats.png

    Example of statistical summary table: each row is associated to an ROI
    (the first row gives the statistics for the whole data).

Histogram
^^^^^^^^^

Compute histogram of selected image and show it in the Signal Panel.

Parameters are:

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Parameter
      - Description
    * - Bins
      - Number of bins
    * - Lower limit
      - Lower limit of the histogram
    * - Upper limit
      - Upper limit of the histogram

.. figure:: /images/shots/i_histogram.png

    Example of histogram.

Intensity profiles
^^^^^^^^^^^^^^^^^^

Profiles are defined in the physical coordinates of the image, like regions of
interest and analysis results. The X axis of the resulting signals holds physical
coordinates (line and average profiles) or distances (segment and radial
profiles), with the unit of the corresponding axis of the image. Segment and
radial profiles require the same unit on the X and Y axes of the image.

Line profile
~~~~~~~~~~~~

Extract an horizontal or vertical profile from each selected image, and create
new signals from these profiles. The profile is extracted along the row (or column)
of pixels whose center is the nearest to the given Y (or X) coordinate.

.. figure:: /images/shots/i_profile.png

    Line profile dialog. Parameters may also be set manually
    ("Edit profile parameters" button).

Segment profile
~~~~~~~~~~~~~~~

Extract a segment profile from each selected image, and create new signals
from these profiles. The segment is sampled at regular steps from its start point
to its end point included, with one sample per pixel along the axis where it spans
the most pixels, each sample taking the value of the nearest pixel.

Average profile
~~~~~~~~~~~~~~~

Extract an horizontal or vertical profile averaged over a rectangular area, from
each selected image, and create new signals from these profiles. The pixels whose
centers lie inside the rectangle (bounds included) are averaged, as for
rectangular regions of interest.

.. figure:: /images/shots/i_profile_average.png

    Average profile dialog: the area is defined by a rectangle shape.
    Parameters may also be set manually ("Edit profile parameters" button).

Radial profile extraction
~~~~~~~~~~~~~~~~~~~~~~~~~

Extract a radial profile from each selected image, and create new signals from
these profiles.

The following parameters are available:

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Parameter
      - Description
    * - Center
      - Center around which the radial profile is computed: centroid, image center, or user-defined
    * - X
      - X coordinate of the center (if user-defined), in physical units
    * - Y
      - Y coordinate of the center (if user-defined), in physical units

Horizontal and vertical projections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute horizontal and vertical projection profiles:

- Horizontal projection: Sum the pixel values along each column (projection on the x-axis).
- Vertical projection: Sum the pixel values along each row (projection on the y-axis).

Centroid
^^^^^^^^

Compute the centroid of the image using a robust adaptive algorithm.

DataLab uses the :py:func:`sigima.tools.image.get_centroid_auto` function to estimate
the image centroid.

This function combines the robustness of a Fourier-based approach
(as discussed by `Weisshaar et al. <http://www.mnd-umwelttechnik.fh-wiesbaden.de/pig/weisshaar_u5.pdf>`_)
with fallback mechanisms designed to handle pathological cases, such as:

- truncated or asymmetric shapes,
- off-center objects,
- strong background noise.

Internally, :py:func:`sigima.tools.image.get_centroid_auto` computes a reference
centroid with a projected profile-based method
(:py:func:`sigima.tools.image.get_projected_profile_centroid`), and selects, between
the Fourier result and a standard centroid from `scikit-image`, the one which is the
most consistent with this reference.

This strategy ensures accurate and stable results across a wide range
of image types — from clean laboratory data to noisy or partial acquisitions.

Minimum enclosing circle center
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With Sigima 1.4.1 or later, compute the smallest circle containing the physical
centers of the pixels strictly above the midpoint of the image value range.
The X and Y units must match. Earlier versions fit a contour and could leave
selected pixel centers outside the circle. A single isolated hot pixel above the
threshold enlarges the circle: the result is not a robust measure of a beam
width.

2D peak detection
^^^^^^^^^^^^^^^^^

Automatically find peaks on image using a minimum-maximum filter algorithm.

.. figure:: /images/shots/i_peak2d_test.png

    Example of 2D peak detection.

.. seealso::
    See :ref:`ref-to-2d-peak-detection` for more details on algorithm and associated parameters.

Contour detection
^^^^^^^^^^^^^^^^^

Automatically extract contours and fit them using a circle or an ellipse,
or directly represent them as a polygon.

.. figure:: /images/shots/i_contour_test.png

    Example of contour detection.

.. seealso::
    See :ref:`ref-to-contour-detection` for more details on algorithm and associated parameters.

.. note:: Computed scalar results are systematically stored as metadata.
    Metadata is attached to image and serialized with it when exporting
    current session in a HDF5 file.

Circle Hough transform
^^^^^^^^^^^^^^^^^^^^^^

Detect circular shapes using circle Hough transform
(implementation based on `skimage.transform.hough_circle_peaks <https://scikit-image.org/docs/stable/api/skimage.transform.html?highlight=hough#skimage.transform.hough_circle_peaks>`_).

.. _ima-blob-detection:

Blob detection
^^^^^^^^^^^^^^

Blob detection (DOG)
    Detect blobs using Difference of Gaussian (DOG) method
    (implementation based on `skimage.feature.blob_dog <https://scikit-image.org/docs/stable/api/skimage.feature.html#blob-dog>`_).

Blob detection (DOH)
    Detect blobs using Determinant of Hessian (DOH) method
    (implementation based on `skimage.feature.blob_doh <https://scikit-image.org/docs/stable/api/skimage.feature.html#blob-doh>`_).

Blob detection (LOG)
    Detect blobs using Laplacian of Gaussian (LOG) method
    (implementation based on `skimage.feature.blob_log <https://scikit-image.org/docs/stable/api/skimage.feature.html#blob-log>`_).

Blob detection (OpenCV)
    Detect blobs using OpenCV implementation of `SimpleBlobDetector <https://docs.opencv.org/3.4/d0/d7a/classcv_1_1SimpleBlobDetector.html>`_.

.. note::
    **Automatic ROI creation for detection features**

    All detection features (2D peak detection, contour detection, circle Hough
    transform, and blob detection) support automatic ROI creation around detected
    objects. Except for contour detection (whose ROIs follow the shape of each
    detected contour, see :ref:`ref-to-contour-detection`), this feature:

    - Creates rectangular or circular ROIs around each detected feature
    - Automatically sizes ROIs based on minimum distance between detections
    - Requires at least 2 detected objects to determine appropriate ROI size
    - Enables subsequent processing on individual detected regions

    To use this feature, enable "Create regions of interest" in the detection
    parameters dialog and choose the desired ROI geometry.

    The created ROIs are **added to the regions of interest already defined** on
    the image, instead of replacing them: running several detections in a row
    accumulates their results, and no destructive confirmation dialog is shown.
    They are ordinary ROIs, which may be moved, resized, or deleted afterwards
    like any manually defined region.

Show results
^^^^^^^^^^^^

Show the results of all analyses performed on the selected images. This shows the
same table as the one shown after having performed a computation.

Each row of the table starts with the number of the image, as shown in the image
list (see :ref:`overview`), its title, the region of interest (when results are
computed on regions of interest) and the analysis function.

Results label
^^^^^^^^^^^^^

Toggle the visibility of result labels on the plot. When enabled, this checkable
menu item displays result annotations (such as centroid markers, detected contours,
blob circles, or other analysis shapes) directly on the image plot.

This option is synchronized between Signal and Image panels and persists across
sessions. It is only enabled when results are available for the selected image.

Plot results
^^^^^^^^^^^^

Plot the results of analyses performed on the selected images, with user-defined
X and Y axes (e.g. plot the contour circle radius as a function of the image number).

Delete results
^^^^^^^^^^^^^^

Delete analysis results of the selected images: this submenu lists the results
(one entry per result, to delete it individually), followed by a
"Delete all results..." entry.
