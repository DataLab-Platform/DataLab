.. _mcp_server:

External assistants (MCP)
=========================

.. meta::
    :description: Connect an external AI assistant to DataLab, the open-source scientific data analysis and visualization platform, with the Model Context Protocol (MCP)
    :keywords: DataLab, MCP, Model Context Protocol, AI, assistant, VS Code, Copilot, agent

DataLab includes a **Model Context Protocol (MCP)** server: an external
assistant, e.g. GitHub Copilot in VS Code, can then use the tools of the
:ref:`ai_assistant` on the open DataLab session to list the signals and images,
inspect them, create synthetic data, load files, run processing and analysis
features, plugin actions and macros, and read their results.

The assistant acts on the objects shown in DataLab: you see the results appear,
and you confirm every action modifying the workspace, unless you approve the
calls automatically, and every macro run (see :ref:`mcp_security`).

.. note::

    The MCP server needs the optional ``mcp`` package. It is included in the
    standalone version of DataLab; with pip, install it with
    ``pip install datalab-platform[mcp]``. Without it, the
    **File > Connect an external assistant (MCP)...** action is disabled and
    its tooltip explains how to install it.

Starting the server
-------------------

1. Select **File > Connect an external assistant (MCP)...**, or click **MCP
   server...** in the toolbar of the AI Assistant panel.
2. Click **Start server**. The dialog shows the URL of the server (by default
   ``http://127.0.0.1:18090/mcp``, or the next free port) and its token.
3. Choose a connection method and copy the configuration given by the dialog
   (see below). The recommended stdio configuration is available even before
   starting the server.

The server stops when you click **Stop server** or when DataLab closes. It
listens on this computer only (``127.0.0.1``); the preferred port can be
changed in the **General** tab of the settings, and the ``DATALAB_MCP_PORT``
environment variable overrides it.

To start the server whenever DataLab opens, check **Start the MCP server
automatically when DataLab opens** in the dialog or the corresponding option
in the **General** settings. Alternatively, start DataLab with
``DATALAB_MCP_ENABLED=1`` in its environment. Automatic start is off by default.

Connecting an assistant
-----------------------

The assistant must run on the **same computer** as DataLab. A remote agent or
container cannot use the local bridge or reach DataLab through its own
``127.0.0.1``.

Stdio bridge (recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^

Select **Stdio bridge (recommended)** and copy the configuration. It contains
the absolute path of the ``datalab-mcp`` console command (``DataLab-mcp.exe``
in the standalone version), but neither the server URL nor its token:

.. code-block:: json

    {
      "mcpServers": {
        "datalab": {
          "type": "stdio",
          "command": "<absolute path of datalab-mcp>",
          "args": [],
          "tools": ["*"]
        }
      }
    }

The bridge reads the connection file written by DataLab. The configuration
therefore stays the same when the token is renewed, when DataLab restarts, or
when the server uses another port. If the server stops, reconnect the
assistant after starting it again. When DataLab uses a non-default configuration
directory, the dialog includes its connection-file path in ``args``: copy those
arguments as well.

To diagnose the connection, run ``datalab-mcp --check`` in a terminal (or
``DataLab-mcp.exe --check`` in the standalone installation directory). If the
configuration includes ``--connection-file``, pass the same argument to
``--check``. The bridge also accepts ``--wait SECONDS`` to wait for DataLab to
start; by default it reports a missing server immediately.

HTTP with an environment token
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Select **HTTP with environment token** while the server is running. This method
requires a token that does not change:

- Set ``DATALAB_MCP_TOKEN`` to the same value in the environments of DataLab
  and the assistant **before starting them**. It must contain at least 32
  printable ASCII characters without whitespace. When this variable is set,
  **Renew** is disabled.
- Alternatively, enable **Persistent MCP token** in the settings and set
  ``DATALAB_MCP_TOKEN`` in the assistant's environment to the token displayed by
  DataLab. If you renew that token, update the assistant's environment too.

The configuration contains a reference to the environment variable, not its
value:

.. code-block:: json

    {
      "mcpServers": {
        "datalab": {
          "type": "http",
          "url": "http://127.0.0.1:18090/mcp",
          "headers": {
            "Authorization": "Bearer ${DATALAB_MCP_TOKEN}"
          },
          "tools": ["*"]
        }
      }
    }

The dialog warns if the server is using a port other than the preferred one:
its URL may change on the next start. Update the assistant's configuration if
that happens. Never put the token itself in a shared configuration file.

VS Code Copilot
^^^^^^^^^^^^^^^

For a Copilot session in VS Code, save the configuration as ``.mcp.json`` at
the workspace root, or use **MCP: Add Server > Copilot Global** for your user
configuration. Start the ``datalab`` server from **MCP: List Servers**, then
ask Copilot, for example: *"List the signals of DataLab, compute the FFT of the
first one and give me the frequency of its main peak"*.

The former editor-managed ``.vscode/mcp.json`` format with a prompted token is
not the portable format used by Copilot sessions. See the `VS Code MCP
configuration reference <https://code.visualstudio.com/docs/agents/reference/mcp-configuration>`_
for the supported locations and fields. Other assistants may use different
configuration locations or fields; follow their documentation.

Available tools
---------------

The server publishes the tools of the :ref:`ai_assistant`: ``list_objects``,
``get_current_panel``, ``get_object_info``, ``list_available_operations``,
``get_api_help``, ``capture_view``, ``create_synthetic_signal``,
``create_synthetic_image``, ``load_file``, ``apply_operation``,
``get_results``, ``list_plugin_actions``, ``trigger_plugin_action``,
``create_and_run_macro`` and ``get_macro_console_output``.

- ``list_available_operations`` describes the parameters of each processing
  feature: types, choices, bounds, units and default values.
- ``apply_operation`` runs a processing or analysis feature on the objects
  given by their UUID (``target_uuids``, and ``operand_uuid`` for the
  operations with a second operand), or on the selected objects. It returns the
  new objects, the analysis results with their units, and the errors and
  warnings of the computation.
- ``get_results`` returns the analysis results stored in objects.
- ``load_file`` loads a file given by its absolute path on the computer running
  DataLab. Headerless RAW images need their import parameters: no dialog box
  asks for them.
- ``trigger_plugin_action`` runs an action of an installed plugin (see
  ``list_plugin_actions``) on the objects given by their UUID
  (``target_uuids``), or on the selected objects, and returns the new objects.
  Some actions open dialog boxes: complete them in DataLab before the call
  times out (5 minutes, including its confirmation).
- ``create_and_run_macro`` runs a Python macro without adding it to the Macro
  panel, and returns its console output. When the assistant only writes a
  macro, without running it, the macro is added to the Macro panel. Macros
  drive DataLab through its remote control server: keep the **RPC server**
  option of the **General** settings enabled (default).

The macro tool is published while the **Allow AI to create and run macros**
option of the **AI Assistant** settings is enabled, as for the AI Assistant
panel. A change of this option applies to the next requests: reconnect the
assistant to update its list of tools.

.. _mcp_security:

Security
--------

- **Local only**: the server listens on ``127.0.0.1`` and refuses requests
  addressed to another host or coming from a web page of another origin.
- **Token**: every request needs the token. By default, a new token is created
  at each start of the server; with the **Persistent MCP token** option of the
  settings, the token is kept between sessions, in a file of the DataLab
  configuration directory readable by you only. **Renew** replaces the token:
  the assistants using the former one are refused. ``DATALAB_MCP_TOKEN``, if
  set, takes precedence over these options.
- **Connection file**: while the server runs, its URL and token are also
  stored in a connection file for the bridge. It is created with user-only
  permissions on POSIX; on Windows it inherits the permissions of your user
  profile. Keep the configuration directory private, especially if you use a
  custom directory. Other processes running as the same operating-system user
  can read the token: the user account is the security boundary.
- **Confirmation**: every action modifying the workspace shows a confirmation
  dialog naming the external assistant, as in the AI Assistant panel. The
  read-only tools do not need confirmation. To let the external assistant work
  without confirmation, check **Approve the calls automatically** in the MCP
  dialog (or the **Approve external assistant calls automatically** option of
  the settings): the actions modifying the workspace then run directly, and
  remain visible in DataLab.
- **Code execution**: macros and plugin actions run Python code with your
  rights, beyond DataLab. You always confirm macro runs, even when the calls
  are approved automatically: read the code shown by the dialog before running
  it. To prevent assistants from running macros, disable **Allow AI to create
  and run macros** in the **AI Assistant** settings.
- **One call at a time**: calls are run one after the other on the DataLab
  session; a call which has not started yet is cancelled when the server stops.
  While a call waits for a dialog box, e.g. the confirmation or a dialog box of
  a plugin action, the other calls are refused.

.. warning::

    The external assistant receives the information returned by the tools, e.g.
    the titles, metadata and results of your objects, a capture of the view or
    the output of a macro, and may send it to the language model it uses. Use a
    model and a provider suited to the confidentiality of your data.

.. seealso::

    The :ref:`ai_assistant` describes the tools, and the :ref:`ref-to-webapi`
    gives programmatic access to DataLab from notebooks.
