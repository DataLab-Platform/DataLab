.. _sig-menu-roi:

Regions Of Interest (ROI)
=========================

This section describes how to manipulate Regions Of Interest (ROIs) for signals in DataLab.

.. figure:: /images/shots/s_roi.png

    Screenshot of the "ROI" menu.

The "ROI" menu allows you to manage Regions Of Interest (ROIs) associated with the current signal.

.. seealso::

    For more information about signal metadata, see the :ref:`sig-menu-edit` section.

The Regions Of Interest (ROI) are signal areas that are defined by the user to perform specific operations, processing, or analysis on them.

ROI are taken into account almost in all computing features in DataLab:

- The "Operations" menu features are done only on the ROI if one is defined.

- The "Processing" menu actions are performed only on the ROI if one is defined (except if the operation changes the number of points, like interpolation or resampling, or if the destination signal data type is different from the source's, like in the Fourier analysis features).

- The "Analysis" menu actions generally analyze each ROI if defined. Statistics
  also include a whole-signal row, identified by ROI index ``-1``.

.. note::

    ROI are stored as metadata, and thus attached to signal.

.. note::

    On the plot, each ROI is drawn as a translucent area **clipped to the signal
    curve** (with a baseline at ``y = 0``, or at the bottom of the canvas on a
    logarithmic Y axis), instead of a rectangle spanning the whole canvas height.
    Successive ROIs use different colors, taken from a cyclic ten-color palette:
    the color is derived from the ``ROI<n>`` title index, so a given ROI keeps
    the same color across deletions, reorderings and editor reopenings. Only the
    coordinates are stored: these visual properties are recomputed each time the
    ROIs are drawn.

The "ROI" menu allows you to:

- "Edit graphically" |edit_roi|: add, remove, move or resize signal ROIs. Drag the center line of a segment defined in sample indices: on confirmation it snaps to the nearest sample and keeps its sample count, even at the ends of the signal. Drag an endpoint marker instead to resize it. For a single sample, drag the line away from the marker to move it.

  When multiple signals are selected, they are overlaid in the dialog, regardless of
  the main plot layout. The ROI of the reference signal is used as the starting point.
  Changes are applied to all selected signals; later edits affect only the selection.

.. figure:: /images/shots/s_roi_editor.png

    A signal with an ROI.

- "Edit numerically": edit the ROI bounds in physical coordinates. An unchanged field keeps its exact stored value, even if the form shows a rounded value. Accepting the form without edits also preserves ROIs defined in sample indices.

- "Extract" |signal_roi|: extract the defined ROI from the selected signals. This will create a new signal for each ROI (or a single signal, if the "Extract all ROIs into a single signal" option is selected in the dialog), with the same metadata as the original signal, but with the data corresponding to the ROI only. The new signals will be added to the current workspace.

- "Copy" |roi_copy|: copy the defined ROI from the selected signals to the clipboard. This allows you to paste the ROI into another signal or use it in other operations.

- "Paste" |roi_paste|: paste the copied ROI from the clipboard to the selected signals. This will add the ROI to the signals, allowing you to define or modify ROIs based on previously copied ones.

- "Import" |roi_import|: import ROIs from a file. This allows you to load previously saved ROIs into the current signal.

- "Export" |roi_export|: export the defined ROIs to a file. This allows you to save the ROIs for later use or to share them with others.

- "Remove" |roi_delete|: remove a single ROI (one entry per ROI of the selected signal) or all defined ROIs for the selected signals ("Remove all").

.. figure:: /images/shots/s_roi_dialog.png

    ROI extraction dialog: the ROI is defined by moving the position and adjusting the width of an horizontal range.

.. |edit_roi| image:: ../../../datalab/data/icons/roi/roi.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |signal_roi| image:: ../../../datalab/data/icons/roi/roi_sig.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |roi_copy| image:: ../../../datalab/data/icons/roi/roi_copy.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |roi_paste| image:: ../../../datalab/data/icons/roi/roi_paste.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |roi_import| image:: ../../../datalab/data/icons/roi/roi_import.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |roi_export| image:: ../../../datalab/data/icons/roi/roi_export.svg
    :width: 24px
    :height: 24px
    :class: dark-light

.. |roi_delete| image:: ../../../datalab/data/icons/roi/roi_delete.svg
    :width: 24px
    :height: 24px
    :class: dark-light
