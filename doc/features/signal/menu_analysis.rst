.. _sig-menu-analysis:

Analysis features on Signals
=============================

This section describes the signal analysis features available in DataLab.

.. seealso::

    :ref:`sig-menu-operations` for more information on operations that can be performed
    on signals, or :ref:`sig-menu-processing` for information on processing features on
    signals.

.. figure:: /images/shots/s_analysis.png

    Screenshot of the "Analysis" menu.

When the "Signal Panel" is selected, the menus and toolbars are updated to
provide signal-related actions.

The "Analysis" menu allows you to perform various computations on the
selected signals, such as statistics, full width at half-maximum, or
full width at 1/e².

.. note::

    In DataLab vocabulary, an "analysis" is a feature that computes a scalar
    result from a signal. This result is stored as metadata, and thus attached
    to signal. This is different from a "processing" which creates a new signal
    from an existing one. The "Histogram" feature is an exception: it creates a
    new signal from each selected signal.

Statistics
^^^^^^^^^^

Compute statistics on selected signal and show a summary table.

.. figure:: /images/shots/s_stats.png

    Example of statistical summary table: each row is associated to an ROI
    (the first row gives the statistics for the whole data).

Histogram
^^^^^^^^^

Compute histogram of selected signal and show it.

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

.. figure:: /images/shots/s_histogram.png

    Example of histogram.

Full width at half-maximum
^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute the Full Width at Half-Maximum (FWHM) of selected signal, using one of the following methods:

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Method
      - Description
    * - Zero-crossing
      - Find the zero-crossings of the signal after having centered its amplitude around zero
    * - Gauss
      - Fit data to a Gaussian model using least-square method
    * - Lorentz
      - Fit data to a Lorentzian model using least-square method
    * - Voigt
      - Fit data to a Voigt model using least-square method

.. figure:: /images/shots/s_fwhm.png

    The computed result is displayed as an annotated segment.

.. note::

    The **Zero-crossing** method (default) estimates the baseline and the amplitude
    from the data: it is robust to noise, but it overestimates the width of smooth
    peaks, e.g. by about 2.5 % to 7 % for a noise-free Gaussian peak, depending on
    the baseline level. For a peak of known shape, prefer the corresponding fitting
    method (**Gauss**, **Lorentz** or **Voigt**).

Full width at 1/e²
^^^^^^^^^^^^^^^^^^

Fit data to a Gaussian model using least-square method.
Then, compute the full width at 1/e².

.. note:: Computed scalar results are systematically stored as metadata.
    Metadata is attached to signal and serialized with it when exporting
    current session in a HDF5 file.

Full width at y=...
^^^^^^^^^^^^^^^^^^^

Compute the full width of the selected signal at a given ordinate value, chosen
by moving a horizontal cursor in a dialog box. The computed result is displayed
as an annotated segment.

Abscissa of the minimum and maximum
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute the smallest argument of the minima and the smallest argument of the maxima of
the selected signal.

First abscissa at y=...
^^^^^^^^^^^^^^^^^^^^^^^

Compute the abscissa at a given ordinate value for the selected signal (using linear
interpolation), chosen by moving a horizontal cursor in a dialog box.
If there is no solution, the displayed result is NaN.
If there are multiple solutions, the displayed result is the first one.

Ordinate at x=...
^^^^^^^^^^^^^^^^^

Compute the ordinate at a given abscissa value for the selected signal (using linear
interpolation), chosen by moving a vertical cursor in a dialog box.
If the abscissa is outside the signal range, the displayed result is NaN.

Peak detection
^^^^^^^^^^^^^^

DataLab offers two complementary ways to detect peaks. Both produce the
same result: an *XY-markers* :class:`~sigima.objects.scalar.TableResult`
attached to the signal (visible from *Analysis ▸ Show results* and overlayed
on the curve).

.. list-table::
    :header-rows: 1
    :widths: 30, 70

    * - Entry point
      - Description
    * - **Extract peak positions**
      - Parametric entry: fill the standard parameter dialog
        (threshold, minimum distance) and run.
    * - **Peak detection...**
      - Interactive entry: opens a dedicated dialog where the threshold
        is adjusted by moving a horizontal marker and the minimum
        distance by a slider. Detected peaks update live as vertical
        markers.

.. figure:: /images/shots/s_peak_detection.png

    *Peak detection* dialog: threshold is adjustable by moving the
    horizontal marker, peaks are detected automatically (see vertical
    markers with labels indicating peak position).

.. tip::

    To rebuild the historical *sticks* signal from the detected peaks, use
    *Operations ▸ Create signal from markers table…* on the selected signal.

Sampling rate and period
^^^^^^^^^^^^^^^^^^^^^^^^

Compute the sampling rate and period of selected signal.

.. warning:: This feature assumes that the X values are regularly spaced.

Dynamic parameters
^^^^^^^^^^^^^^^^^^

Compute the following dynamic parameters on selected signal:

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Parameter
      - Description
    * - f
      - Frequency (sinusoidal fit)
    * - ENOB
      - Effective Number Of Bits
    * - SNR
      - Signal-to-Noise Ratio
    * - SINAD
      - Signal-to-Noise And Distortion Ratio
    * - THD
      - Total Harmonic Distortion
    * - SFDR
      - Spurious-Free Dynamic Range

Bandwidth at -3 dB
^^^^^^^^^^^^^^^^^^

Determine the bandwidth at -3 dB by identifying the range of abscissa values where the signal remains greater than its maximum value minus 3 dB.

.. warning::

  This feature requires that the signal is expressed in decibels (dB).

Contrast
^^^^^^^^

Compute the contrast of selected signal.

The contrast is defined as the ratio of the difference and the sum of the maximum
and minimum values:

.. math::
    \text{Contrast} = \dfrac{\text{max}(y) - \text{min}(y)}{\text{max}(y) + \text{min}(y)}

.. note::

  This feature assumes that the signal is a profile from an image, where the contrast
  is meaningful. This justifies the optical definition of contrast.

Extract pulse features
^^^^^^^^^^^^^^^^^^^^^^

Perform comprehensive pulse analysis on selected signals, automatically extracting timing and amplitude characteristics for step and square pulse signals.

This feature provides automated pulse characterization with intelligent signal type recognition and robust parameter extraction for digital signal analysis, oscilloscope measurements, and pulse timing validation.

.. figure:: /images/shots/s_pulse_features.png

    Pulse features results as displayed in the Signal View.

**Key Capabilities:**

* **Automated signal recognition**: Heuristically identifies step or square signal type for analysis
* **Polarity detection**: Automatically determines positive/negative pulse polarity using baseline comparison
* **Comprehensive timing measurements**: Extracts rise time, fall time, FWHM, and timing parameters at specific amplitude fractions
* **Baseline characterization**: Analyzes start and end baseline regions for accurate feature computation
* **Robust algorithms**: Uses advanced statistical methods with noise tolerance and error handling

**Parameters:**

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Parameter
      - Description
    * - Signal shape
      - Signal type selection: Auto (automatic detection), Step, or Square
    * - Start baseline min
      - Lower X boundary for the start (initial) baseline region
    * - Start baseline max
      - Upper X boundary for the start (initial) baseline region
    * - End baseline min
      - Lower X boundary for the end (final) baseline region
    * - End baseline max
      - Upper X boundary for the end (final) baseline region
    * - Rise/Fall time
      - Reference levels for rise/fall time measurement with predefined choices: 5%-95% (High precision), 10%-90% (IEEE standard), 20%-80% (Noisy signals), 25%-75% (Alternative)

**Extracted Features:**

The analysis computes the following pulse characteristics:

.. list-table::
    :header-rows: 1
    :widths: 25, 75

    * - Feature
      - Description
    * - Signal shape
      - Detected signal type (STEP or SQUARE)
    * - Polarity
      - Signal polarity (+1 for positive, -1 for negative pulses)
    * - Amplitude
      - Absolute difference between the baseline and plateau means; the analysis requires usable baseline and plateau regions
    * - Offset
      - Mean of the initial baseline, with its original sign in Sigima 1.4.1 or later
    * - Rise time
      - Time from the lower to upper reference levels during rising edge
    * - Fall time
      - Time from the lower to upper reference levels during falling edge (square pulses only)
    * - FWHM
      - Full Width at Half Maximum (square pulses only)
    * - x50
      - Time at which signal reaches 50% of maximum amplitude
    * - x100
      - Time at which signal reaches 100% of maximum amplitude (plateau start)
    * - Foot duration
      - Duration of flat region before pulse rise
    * - Baseline ranges
      - Extracted start and end baseline boundary coordinates

.. note::

    Results are displayed in a table and as visual annotations on the signal plot. For step signals, fall-related parameters (fall_time, fwhm) are not applicable; columns containing only unavailable values may be omitted. The feature works best with well-defined pulse signals that have clear baseline regions. For smooth peaks (e.g. Gaussian ones), the amplitude is underestimated and the FWHM overestimated by several percent, depending on the baseline level: for a peak of known shape, prefer a fitting method.

Show results
^^^^^^^^^^^^

Show the results of all analyses performed on the selected signals. This shows the
same table as the one shown after having performed a computation.

Each row of the table starts with the number of the signal, as shown in the signal
list (see :ref:`overview`), its title, the region of interest (when results are
computed on regions of interest) and the analysis function.

Results label
^^^^^^^^^^^^^

Toggle the visibility of result labels on the plot. When enabled, this checkable
menu item displays result annotations (such as FWHM, peak positions, or other
analysis markers) directly on the signal plot.

This option is synchronized between Signal and Image panels and persists across
sessions. It is only enabled when results are available for the selected signal.

Plot results
^^^^^^^^^^^^

Plot the results of analyses performed on the selected signals, with user-defined
X and Y axes (e.g. plot the FWHM as a function of the signal index).

Delete results
^^^^^^^^^^^^^^

Delete analysis results of the selected signals: this submenu lists the results
(one entry per result, to delete it individually), followed by a
"Delete all results..." entry.
