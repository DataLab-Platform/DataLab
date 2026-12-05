The `datalab-platform` package requires the following Python modules:

.. list-table::
    :header-rows: 1
    :align: left

    * - Name
      - Version
      - Summary
    * - Python
      - >=3.10, <4
      - Python programming language
    * - guidata
      - >= 3.17.3
      - Automatic GUI generation for easy dataset editing and display
    * - PlotPy
      - >= 2.12.1
      - Curve and image plotting tools for Python/Qt applications
    * - Sigima
      - >= 1.4.2
      - Scientific computing engine for 1D signals and 2D images, part of the DataLab open-source platform.
    * - SigimaX
      - >= 1.1.1
      - Reusable GUI components and application utilities, part of the DataLab platform for signal and image processing
    * - datalab-capsule
      - >= 0.2.0, < 0.3
      - Exchange and verify scientific workspace provenance as open RO-Crate capsules (library and CLI, no DataLab required)
    * - NumPy
      - >= 1.22, < 2.6
      - Fundamental package for array computing in Python
    * - SciPy
      - >= 1.10.1, < 1.19
      - Fundamental algorithms for scientific computing in Python
    * - scikit-image
      - >= 0.19.2, < 0.27
      - Image processing in Python
    * - pandas
      - >= 1.4, < 3.1
      - Powerful data structures for data analysis, time series, and statistics
    * - PyWavelets
      - >= 1.2, < 2.0
      - PyWavelets, wavelet transform module
    * - psutil
      - >= 5.9.0
      - Cross-platform lib for process and system monitoring.
    * - packaging
      - >= 21.3
      - Core utilities for Python packages
    * - pip
      - >= 22.2 (python_version < '3.12'), >= 23.1.2
        (python_version >= '3.12' and python_version < '3.14'), >= 25.2
        (python_version >= '3.14')
      - The PyPA recommended tool for installing Python packages.
    * - jedi
      - >= 0.18.2
      - An autocompletion tool for Python that can be used for text editors.
    * - fastapi
      - >= 0.110.0
      - FastAPI framework, high performance, easy to learn, fast to code, ready for production
    * - uvicorn[standard]
      - >= 0.27.0
      - 
    * - pydantic
      - >= 2.0.2
      - Data validation using Python type hints

Optional modules for GUI support (Qt):

.. list-table::
    :header-rows: 1
    :align: left

    * - Name
      - Version
      - Summary
    * - PyQt5
      - >= 5.15.10
      - Python bindings for the Qt cross platform application toolkit

Optional modules for development:

.. list-table::
    :header-rows: 1
    :align: left

    * - Name
      - Version
      - Summary
    * - build
      - 
      - A simple, correct Python build frontend
    * - babel
      - 
      - Internationalization utilities
    * - Coverage
      - 
      - Code coverage measurement for Python
    * - pylint
      - 
      - python code static checker
    * - ruff
      - 
      - An extremely fast Python linter and code formatter, written in Rust.
    * - pre-commit
      - 
      - A framework for managing and maintaining multi-language pre-commit hooks.

Optional modules for building the documentation:

.. list-table::
    :header-rows: 1
    :align: left

    * - Name
      - Version
      - Summary
    * - sphinx
      - 
      - Python documentation generator
    * - sphinx_intl
      - 
      - Sphinx utility that make it easy to translate and to apply translation.
    * - sphinx-sitemap
      - 
      - Sitemap generator for Sphinx
    * - sphinxext-opengraph
      - 
      - Sphinx Extension to enable OGP support
    * - myst_parser
      - 
      - An extended [CommonMark](https://spec.commonmark.org/) compliant parser,
    * - sphinx_design
      - 
      - A sphinx extension for designing beautiful, view size responsive web components.
    * - sphinx-copybutton
      - 
      - Add a copy button to each of your code cells.
    * - pydata-sphinx-theme
      - 
      - Bootstrap-based Sphinx theme from the PyData community
    * - sphinxcontrib-svg2pdfconverter[CairoSVG]
      - 
      - 

Optional modules for running test suite:

.. list-table::
    :header-rows: 1
    :align: left

    * - Name
      - Version
      - Summary
    * - pytest
      - 
      - pytest: simple powerful testing with Python
    * - pytest-xvfb
      - 
      - A pytest plugin to run Xvfb (or Xephyr/Xvnc) for tests.
    * - httpx
      - 
      - The next generation HTTP client.
    * - pyyaml
      - 
      - YAML parser and emitter for Python