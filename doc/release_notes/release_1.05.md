# Version 1.5 #

## DataLab Version 1.5.0 ##

### Requirements ###

* **Third-party**:
  * The new `mcp` optional dependency (MCP SDK ≥ 1.24, < 2) enables the MCP server and its connection bridge for external assistants: install it with `pip install datalab-platform[mcp]`. It is included in the standalone version.

### ✨ New Features ###

* **External assistants (MCP)**: an external AI assistant, e.g. GitHub Copilot in VS Code, can now work on the open DataLab session through the Model Context Protocol. **File > Connect an external assistant (MCP)...**, also available from the AI Assistant panel, starts a server listening on this computer only, protected by a token, and gives a portable assistant configuration. The recommended connection stays configured when the token or port changes; the server can also start automatically with DataLab. The assistant can do what the AI Assistant panel does: list and inspect signals and images, create synthetic data, load files, run processing and analysis features and plugin actions on the objects it chooses, read their results with their units, and run or write macros. You see the results in DataLab and confirm every action modifying the workspace, unless you approve the calls automatically; macro runs are always confirmed, and the **Allow AI to create and run macros** option applies to external assistants too (closes [Issue #584](https://github.com/DataLab-Platform/DataLab/issues/584)).
* **AI Assistant**: the assistant can now read the analysis results stored in objects (e.g. FWHM or centroid) with their units, apply an operation or a plugin action to given objects instead of the selected ones, and knows the choices, bounds, units and default values of the processing parameters. Invalid parameter values are reported with the valid ones instead of failing later. The assistant is also told when a plugin action fails, or when a macro cannot drive DataLab because the RPC server is disabled (closes [Issue #584](https://github.com/DataLab-Platform/DataLab/issues/584)).
