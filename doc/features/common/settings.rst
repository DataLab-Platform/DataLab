.. _settings:

Settings
========

.. meta::
    :description: Settings of DataLab, the open-source scientific data analysis and visualization platform
    :keywords: DataLab, settings, scientific, data, analysis, visualization, platform

DataLab provides a comprehensive settings dialog to customize the application behavior,
visualization defaults, and I/O operations. The settings are organized into six tabs:
General, Processing, Visualization, I/O, AI Assistant, and Console.

General
-------

The General settings tab contains main window and general feature settings:

.. figure:: /images/shots/settings_main.png

    General settings tab

**Color mode**
    Choose the color mode for the application interface (e.g., light, dark, or auto).

**Show welcome page when the current panel is empty**
    When enabled (default), the welcome page is shown when DataLab starts and whenever the current signal or image panel is empty (see :ref:`welcome_page`).

**Welcome page application rows**
    Maximum number of application tile rows on the welcome page, from 1 to 10 (default: 2). Other applications remain available from the :ref:`applications_panel`.

**Process isolation**
    When enabled, each computation runs in a separate process, preventing the application
    from freezing during long computations. This is the recommended setting for better
    responsiveness. Changing this option requires restarting DataLab.

**RPC server**
    Enable the RPC (Remote Procedure Call) server to communicate with external applications,
    such as your own scripts running in Spyder, Jupyter, or other software. This allows
    programmatic control of DataLab. Changing this option requires restarting DataLab.

**Web API localhost bypass**
    When enabled (default), connections from localhost (127.0.0.1) to the Web API do not
    require authentication. This simplifies notebook integration when DataLab-Kernel runs
    on the same machine. Disable for stricter security if needed.

    .. note::

        When this option is enabled, any application running on your local machine and
        any web page open in your browser can access the DataLab Web API without a
        token. Disable this option if you need stricter security.

**Memory threshold**
    Set a threshold (in MB, default: 500) below which a warning is displayed before
    loading new data. This helps prevent out-of-memory errors when working with large
    datasets. Set to 0 to disable the warning.

The "Signal and image lists" group contains the display settings of the lists
of signals, images and groups (see :ref:`overview`):

**Show delete button when hovering list items**
    When enabled (default), a delete button appears at the right of the signal,
    image or group under the mouse cursor in the signal and image lists (see
    :ref:`overview`). Disable this option to hide the button: items can still be
    deleted with the "Remove" action of the "Edit" menu, or with the
    :kbd:`Delete` key.

**Show object numbers in lists**
    When enabled (default), the signal and image lists show the number of each
    signal or image (counted across groups) and of each group (``G1``, ``G2``,
    ...) at the left of its title (see :ref:`overview`). These numbers are the
    ones used to get objects from the internal console (e.g. ``dl[3]``), macros
    and remote clients.

**Object references in lists**
    Position of the ``#UUID8`` reference of each signal or image (``#gUUID8`` for
    groups) in the signal and image lists (see :ref:`overview`): below its title
    (default, each item then takes two lines), after its title, on the same line
    (which keeps one line per item, for compact lists), or hidden. Whatever this
    option, the tooltip of each item gives its reference.

.. note::

    Plugin-related settings (global enabling of third-party plugins, per-plugin
    enabling and additional plugin directories) are not part of this dialog:
    they are grouped in the plugin configuration dialog, available from the
    ``Plugins > Configure plugins...`` menu action (see :ref:`about_plugins`).

Processing
----------

The Processing settings tab controls computation behavior and default parameters:

.. figure:: /images/shots/settings_proc.png

    Processing settings tab

**Operation mode**
    Choose the operation mode for computations taking N inputs:

    - **Single**: single operand mode
    - **Pairwise**: pairwise operation mode

    .. note::

        These operation modes determine how DataLab handles computations involving
        multiple objects. They apply to two types of operations:

        - **N→1 operations**: Combine N (≥2) objects into 1 output (e.g. sum, average)
        - **N+1→N operations**: Apply an operation between N (≥1) objects and 1 operand
          to produce N outputs (e.g. difference, division)

        **Single operand mode** (default): Operations are applied independently within
        each group.

        - For **N→1 operations**: All objects in each group are combined into one result
          per group. Example with groups G1={A, B} and G2={C, D}, sum operation:

          - Result: Σ(A,B) and Σ(C,D) (one per group)

        - For **N+1→N operations**: Each selected object is combined with a single
          reference operand. Example with groups G1={A, B} and G2={C, D}, difference
          with reference R:

          - In G1: A-R, B-R
          - In G2: C-R, D-R

        **Pairwise operation mode**: Objects from different groups are combined at
        matching positions (all groups must have the same number of objects).

        - For **N→1 operations**: Objects at the same position in each group are
          combined. Example with groups G1={A, B} and G2={C, D}, sum operation:

          - Result: A+C and B+D (pairing by position)

        - For **N+1→N operations**: Objects at matching positions are combined pairwise.
          Example with groups G1={A, B}, G2={C, D}, difference with group G3={E, F}:

          - New group 1: A-E, B-F
          - New group 2: C-E, D-F

**References in result titles**
    Choose how source objects are represented in titles generated for computation
    results:

    - **Source UUID** (default): use stable 8-character references derived from each
      source object's UUID.
    - **Source title**: use the source objects' live current titles, so references
      follow later renames. References nested in processing chains are resolved
      too, e.g. ``derivative(derivative(My signal))``.

    This setting changes only the displayed reference, in the object trees, plot
    legends, plot titles and labels added with *Add object title to plot*. The
    title edited in the Properties panel keeps its stored references. Result titles
    store 8-character references (``g``-prefixed for groups), while each object's
    identity remains its full UUID. Signal, image and group items in the trees show
    their own ``#UUID8`` (or ``#gUUID8``) reference below their title, or after it
    (see *Object references in lists* in the "General" tab).

**Use current signal bounds**
    When enabled, the xmin and xmax values for new signals are initialized from
    the current signal's bounds. When disabled, default values are used.

**Use current image dimensions**
    When enabled, the width and height values for new images are initialized from
    the current image's dimensions. When disabled, default values are used.

**FFT shift**
    Enable FFT shift to center the zero-frequency component in the frequency spectrum
    for easier visualization and analysis.

**Auto-normalize convolution/deconvolution kernel**
    When enabled, convolution and deconvolution kernels are automatically normalized,
    for signals and images, to preserve signal energy and image intensity. This option
    is disabled by default.

**Extract multiple ROIs in a single object**
    When enabled, multiple regions of interest (ROIs) are extracted into a single object.
    When disabled, each ROI is extracted into a separate object.

**Ignore warnings during computations**
    Suppress warning messages during computations.

**X-axis**
    Choose the behavior when X arrays are incompatible in multi-signal computations:

    - **Ask before interpolation**: display a confirmation dialog (default)
    - **Interpolate systematically**: automatically interpolate signals

.. _history-session-settings:

History sessions
^^^^^^^^^^^^^^^^

These settings control how new inputs are assigned to history sessions. They
are evaluated only when **Record mode** is enabled and the shared active session
contains actions. No policy decision is needed when the active session is empty;
see :ref:`historypanel` for the complete workflow.

**New object or file**
    Choose what happens when a new object is created or a file is loaded:

    - **Ask** (default): ask whether to start a new session
    - **Always start a new session**: start a session before recording the input
    - **Continue in the current session**: append the input to the active session

**Plugin-created object**
    Choose what happens when a plugin adds one object:

    - **Ask**: ask whether to start a new session
    - **Always start a new session**: start a session before recording the object
    - **Continue in the current session** (default): append the object without a
      modal prompt, so plugin execution is not blocked

**Plugin multi-load**
    Choose what happens when a plugin explicitly groups several object
    additions in one multi-load scope:

    - **Ask once**: ask once whether the whole batch should start a new session
    - **Start a new session**: start one session for the batch
    - **Continue in the current session** (default): append the whole batch to
      the active session

    **Ask once** is the UI label for one durable session decision covering the
    complete explicit plugin multi-load scope, rather than one prompt per
    object. With ordinary **Ask** behavior, repeated prompts for synchronous
    additions to the same panel are debounced during the current Qt event-loop
    turn.

Result management
^^^^^^^^^^^^^^^^^

**Keep results in metadata after computation**
    When enabled, results from previous analyses are kept in the object's metadata after
    computation. When disabled, results are removed. This option is disabled by default
    to avoid confusion from outdated results.

**Show results dialog automatically after processing**
    When enabled, the results dialog is shown automatically after each processing operation
    producing results. When disabled, the results dialog is not shown automatically but
    results can still be viewed using the "Show results..." entry of the "Analysis" menu.

Visualization
-------------

The Visualization settings tab controls how data is displayed. This tab is organized
into four sub-tabs: Common, Signals, Images, and Results.

Common settings
^^^^^^^^^^^^^^^

The Common sub-tab contains settings that apply to all visualizations:

.. figure:: /images/shots/settings_view_common.png

    Visualization settings - Common sub-tab

**Plot toolbar position**
    Choose where to position the plot toolbar (top, bottom, left, or right of the plot).

**Ignore title insertion message**
    Suppress the information message when inserting an object title as an annotation label.

Signals
^^^^^^^

The Signals sub-tab contains settings specific to signal visualizations:

.. figure:: /images/shots/settings_view_signals.png

    Visualization settings - Signals sub-tab

**Default line width**
    Default line width for curves representing signals. This setting affects all signal
    visualizations unless overridden individually. Note: for signals exceeding the line
    width performance threshold (see below), the line width is automatically clamped to
    1.0 for optimal rendering performance. Curves of width 1.0 or less are drawn one
    screen pixel wide, also on high-DPI screens (e.g. with a 150% display scaling),
    which keeps their rendering fast.

**Performance threshold**
    For signals with more than this number of points (default: 1,000), line width is
    automatically limited to 1.0 for performance reasons. This prevents the ~10x rendering
    slowdown caused by Qt's raster engine when drawing thick lines (width > 1.0) on large
    datasets. For smaller signals, the configured default line width applies normally.
    This optimization is transparent and requires no user intervention.

**Use auto downsampling**
    Enable automatic downsampling for large signals to improve performance and
    visualization clarity. Downsampling only affects the display: signal data and
    processing are not modified.

**Downsampling max points**
    Maximum number of points displayed for a signal when auto downsampling is enabled
    (default: 100,000). Signals with more points are downsampled so that at most this
    number of points is displayed.

**Autoscale margin**
    Percentage of margin to add around data when auto-scaling signal plots (default:
    2%). Set to 0% for no margin (exact data bounds).

**DateTime format (s/min/h)**
    Format string for datetime X-axis labels when using standard time units (s, min, h).
    Uses Python's strftime format codes (e.g., %H:%M:%S for hours:minutes:seconds).

**DateTime format (ms/μs/ns)**
    Format string for datetime X-axis labels when using sub-second time units (ms, μs, ns).
    Uses Python's strftime format codes (e.g., %H:%M:%S.%f for hours:minutes:seconds.microseconds).

**Results: edit shape styles**
    Click this button to configure the visual style for annotation shapes
    (rectangles, circles, segments, etc.) displayed on signal plots. This includes:

    - Line style, color, and width
    - Fill pattern, color, and transparency
    - Symbol shape, size, and colors

    These settings apply to all result shapes drawn on signal plots (e.g., peak markers,
    FWHM indicators, feature detection results).

**Results: edit marker styles**
    Click this button to configure the visual style for cursor markers on
    signal plots. This includes:

    - Line style, color, and width
    - Symbol appearance
    - Text label formatting and positioning
    - Background transparency

    These settings apply to cursor-type markers used in signal analysis results.

Images
^^^^^^

The Images sub-tab contains settings specific to image visualizations:

.. figure:: /images/shots/settings_view_images.png

    Visualization settings - Images sub-tab

**Lock aspect ratio to 1:1**
    When enabled, the aspect ratio of images is locked to 1:1. When disabled, the aspect
    ratio is determined by the physical pixel size (default and recommended setting).

**Eliminate outliers**
    Total percentage of histogram mass to clip, split equally between the two ends.
    This adjusts the display contrast without changing image data.
    Recommended values are below 1%.

**Autoscale margin**
    Percentage of margin to add around data when auto-scaling image plots (default:
    1%). Set to 0% for no margin (exact data bounds).

**Default image visualization settings**
    Click this button to configure default visualization settings for images (colormap,
    interpolation, contrast, etc.).

**Results: edit shape styles**
    Click this button to configure the visual style for annotation shapes
    displayed on image plots. Parameters are similar to signal shapes but optimized
    for image visualization (e.g., different colors for better visibility
    on images).

**Results: edit marker styles**
    Click this button to configure the visual style for cursor markers on
    image plots.

Results
^^^^^^^

The Results sub-tab contains settings for displaying analysis results on plots:

.. figure:: /images/shots/settings_view_results.png

    Visualization settings - Results sub-tab

These settings control how analysis results are displayed on plots to prevent
performance issues with large datasets:

**Maximum shapes to draw**
    Maximum number of geometry shapes to draw on the plot (default: 1,000). When
    the number of shapes exceeds this limit, only the first N shapes are drawn
    and a warning label is displayed.

**Maximum cells in label**
    Maximum number of table cells (rows × columns) to display in merged result
    labels on plots (default: 100). When the number of cells exceeds this limit,
    the table is truncated.

**Maximum columns in label**
    Maximum number of columns to display in merged result labels (default: 15).
    When the number of columns exceeds this limit, only the first N columns are
    displayed.

**Show the merged result label by default**
    When enabled, the merged result label is shown on the plot by default for new
    objects. This setting can be toggled per-object using the checkbox in the
    Properties panel.

**Show marker labels in result tables**
    When enabled, a marker-label column is prepended to result tables for marker
    results (XY, X or Y markers), so that each row can be matched with the
    corresponding cross or dashed cursor drawn on the plot. XY markers use numeric
    labels (``#1``, ``#2``, ...), axis markers use letters (``a``, ``b``, ``c``, ...).

.. note::

    These settings affect only the visualization of results on plots. They do not
    affect the actual computation or storage of results in metadata.

I/O
---

The I/O settings tab controls input/output operations:

.. figure:: /images/shots/settings_io.png

    I/O settings tab

**Clear workspace before loading HDF5 file**
    When enabled, the workspace is cleared before loading an HDF5 file.

**Ask before clearing workspace**
    When enabled, a confirmation dialog is displayed before clearing the workspace.

**HDF5 full path in title**
    When enabled, the full path of the HDF5 dataset is used as the title for the
    signal/image object. When disabled, only the dataset name is used.

**HDF5 file name in title**
    When enabled, the HDF5 file name is appended as a suffix to the title of the
    signal/image object.

**Group the images of multi-image files**
    When enabled (default), the images read from a file holding several images (e.g.
    the slices of a NIfTI volume or the pages of a TIFF stack) are gathered in a new
    group named after the file.

.. _ai-assistant-settings:

AI Assistant
------------

The AI Assistant settings tab configures the built-in conversational assistant
(see :ref:`ai_assistant`). The **Settings...** button of the AI Assistant panel
opens this tab directly. The assistant contacts its provider only when you send
a message or click **Test connection**.

.. figure:: /images/shots/settings_ai.png

    The AI Assistant settings tab.

**Provider**
    Backend used to serve the model. ``openai`` covers every OpenAI-compatible
    endpoint (OpenAI, GitHub Models, Azure OpenAI, Ollama, LM Studio, llama.cpp,
    vLLM, ...). Use ``mock`` to try the assistant offline, without any API key:
    it replies with scripted answers triggered by simple keywords.

**Model**
    Name of the model to use, as expected by the provider (e.g. ``gpt-4o-mini``).

**API key**
    Provider API key.

    .. warning::

        This value is stored **in plain text** in the DataLab configuration file.
        It is recommended to leave the field empty and to set the provider's
        standard environment variable instead (e.g. ``OPENAI_API_KEY``): the
        secret is then never written to disk and can be shared with other tools.

**Base URL (optional)**
    Endpoint override for OpenAI-compatible services. Leave empty to use the
    provider default.

**Load preset...**
    Pre-fill *Base URL* and *Model* with a known OpenAI-compatible endpoint
    (OpenAI cloud, Ollama, LM Studio, llama.cpp, vLLM).

**Test connection**
    Probe the configured endpoint to check the URL, the API key and network
    reachability. This does not consume any token.

**Temperature**
    Sampling temperature passed to the model (0 = deterministic).

**HTTP timeout (s)**
    Maximum duration of a single request to the provider.

**Max tool-call iterations**
    Safety cap on the number of tool calls the assistant may chain to answer a
    single question.

**Max history messages (0 = unlimited)**
    Cap the number of past messages sent to the provider on each request. Useful
    with local models having a small context window, where an over-long
    conversation is rejected by the server. The system prompt and the current
    user message are always preserved.

**Auto-approve read-only inspection tools**
    When enabled, tools that only *read* the workspace (listing objects,
    inspecting an object, listing available operations) run without asking for a
    confirmation. Tools that modify the workspace always require an explicit
    confirmation.

**Allow AI to create and run macros (Python code)**
    When enabled, the assistant may propose Python macros, executed with full
    access to DataLab through the proxy API — each execution still requires an
    explicit confirmation. Disable this option to hide the macro tool from the
    model entirely.

Console
-------

The Console settings tab configures the internal console for debugging and advanced users:

.. figure:: /images/shots/settings_console.png

    Console settings tab

**Console enabled**
    Enable the internal Python console for debugging and advanced scripting. Changing
    this option requires restarting DataLab.

**Show console on error**
    When enabled, the console is automatically shown when an error occurs in the
    application. This is useful for debugging as it allows you to see the error
    traceback.

**External editor path**
    Path (or command) of the external editor used to open a source file at the line
    of an error, from a traceback shown in the console or in a warning or error
    message box (default: ``code``, i.e. Visual Studio Code).

**External editor arguments**
    Command-line arguments to pass to the external editor: ``{path}`` and
    ``{line_number}`` are replaced by the path of the file and the line number of
    the error (default: ``-g {path}:{line_number}``).
