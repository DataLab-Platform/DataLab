# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Common functions for metadata adapters.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from guidata.qthelpers import exec_dialog
from guidata.widgets.dataframeeditor import DataFrameEditor
from sigima.objects import GeometryResult, ImageObj, SignalObj, TableResult

from datalab.adapters_metadata.base_adapter import BaseResultAdapter
from datalab.adapters_metadata.geometry_adapter import GeometryAdapter
from datalab.adapters_metadata.table_adapter import TableAdapter
from datalab.config import Conf, _
from datalab.objectmodel import get_number, get_uuid

if TYPE_CHECKING:
    from collections.abc import Callable

    from qtpy.QtWidgets import QWidget

# Registry mapping result typologies to their metadata adapter classes
_ADAPTER_REGISTRY: dict[type, type[BaseResultAdapter]] = {
    GeometryResult: GeometryAdapter,
    TableResult: TableAdapter,
}


def register_result_adapter(
    result_class: type, adapter_class: type[BaseResultAdapter]
) -> None:
    """Register an adapter class for a result typology (extension point for
    new result typologies, e.g. from plugins).

    Args:
        result_class: Result typology to associate with the adapter.
        adapter_class: Adapter class instantiated for results of that typology.
    """
    _ADAPTER_REGISTRY[result_class] = adapter_class


def create_adapter(result: GeometryResult | TableResult) -> BaseResultAdapter:
    """Create the metadata adapter matching the result's typology.

    Resolution first looks up the exact type in the registry, then walks the
    result type's MRO so subclasses of registered typologies are accepted:
    the most specific registered base class wins, regardless of registration
    order.

    Args:
        result: Analysis result to wrap.

    Returns:
        Adapter instance wrapping ``result``.

    Raises:
        TypeError: If no adapter is registered for the result's type.
    """
    adapter_class = _ADAPTER_REGISTRY.get(type(result))
    if adapter_class is None:
        for base in type(result).__mro__[1:]:
            adapter_class = _ADAPTER_REGISTRY.get(base)
            if adapter_class is not None:
                break
    if adapter_class is None:
        raise TypeError(
            f"No result adapter registered for type {type(result).__name__!r}"
        )
    return adapter_class(result)


def alpha_label(index: int) -> str:
    """Return an alphabetic label for a 0-based index.

    Mapping: ``0 → "a"``, ``1 → "b"``, ..., ``25 → "z"``, ``26 → "aa"``, ...

    Used to label axis-marker cursors (X_MARKERS / Y_MARKERS) and the
    corresponding rows in the merged result label, so they can be matched
    to the dashed cursors drawn on the plot.
    """
    if index < 0:
        return ""
    label = ""
    n = index
    while True:
        label = chr(ord("a") + (n % 26)) + label
        n = n // 26 - 1
        if n < 0:
            break
    return label


@dataclasses.dataclass(frozen=True)
class ResultRow:
    """Object and region of interest of a row of a results table"""

    #: Number of the object in its panel, as shown in the signal and image lists
    #: (``dl[number]`` in the internal console)
    number: int
    #: UUID of the object
    uuid: str
    #: Title of the object, with its references not rendered
    title: str
    #: Title of the region of interest (empty for results without ROI)
    roi_title: str
    #: Name of the analysis function
    func_name: str


@dataclasses.dataclass
class ResultData:
    """Result data associated to a shapetype"""

    # We now store adapted objects from the new architecture
    results: list[BaseResultAdapter] | None = None
    #: Rows of the results table, in the order of the results
    rows: list[ResultRow] | None = None
    execution_success: bool = True

    def __bool__(self) -> bool:
        """Return True if there are results stored"""
        return bool(self.results)

    @property
    def category(self) -> str:
        """Return category of results"""
        if not self.results:
            raise ValueError("No result available")
        return self.results[0].category

    @property
    def headers(self) -> list[str]:
        """Return headers of results"""
        if not self.results:
            raise ValueError("No result available")
        # Return the intersection of all headers
        headers = set(self.results[0].headers)
        if len(self.results) > 1:
            for adapter in self.results[1:]:
                headers.intersection_update(adapter.headers)
        return list(headers)

    def __post_init__(self):
        """Check and initialize fields"""
        if self.results is None:
            self.results = []
        if self.rows is None:
            self.rows = []

    def append(self, adapter: BaseResultAdapter, obj: SignalObj | ImageObj) -> None:
        """Append a result adapter

        Args:
            adapter: Adapter to append
            obj: Object associated to the adapter (in a signal or image panel)
        """
        # Check that the adapter is compatible with existing ones
        if self.results:
            if adapter.category != self.results[0].category:
                raise ValueError("Incompatible adapter category")
            if len(set(self.headers).intersection(set(adapter.headers))) == 0:
                raise ValueError("Incompatible adapter headers")
        self.results.append(adapter)
        df = adapter.to_dataframe()
        for i_row_res in range(len(df)):
            roi_title = ""
            if "roi_index" in df.columns:
                i_roi = int(df.iloc[i_row_res]["roi_index"])
                if obj.roi is not None and 0 <= i_roi < len(obj.roi):
                    roi_title = obj.roi.get_single_roi_title(i_roi)
            self.rows.append(
                ResultRow(
                    get_number(obj),
                    get_uuid(obj),
                    obj.title,
                    roi_title,
                    adapter.func_name,
                )
            )


def have_results(objs: list[SignalObj | ImageObj]) -> bool:
    """Return True if any object has results

    Args:
        objs: List of objects

    Returns:
        True if any object has results, False otherwise
    """
    return any(
        item for obj in objs for item in GeometryAdapter.iterate_from_obj(obj)
    ) or any(item for obj in objs for item in TableAdapter.iterate_from_obj(obj))


def have_geometry_results(objs: list[SignalObj | ImageObj]) -> bool:
    """Return True if any object has geometry results

    Args:
        objs: List of objects

    Returns:
        True if any object has geometry results, False otherwise
    """
    return any(item for obj in objs for item in GeometryAdapter.iterate_from_obj(obj))


def create_resultdata_dict(
    objs: list[SignalObj | ImageObj],
) -> dict[str, ResultData]:
    """Return result data dictionary

    Args:
        objs: List of objects

    Returns:
        Result data dictionary: keys are result categories, values are ResultData
    """
    rdatadict: dict[str, ResultData] = {}
    for obj in objs:
        for adapter in list(GeometryAdapter.iterate_from_obj(obj)) + list(
            TableAdapter.iterate_from_obj(obj)
        ):
            rdata = rdatadict.setdefault(adapter.category, ResultData())
            rdata.append(adapter, obj)
    return rdatadict


def build_resultdata_dataframe(
    rdata: ResultData, title_renderer: Callable[[str], str] | None = None
) -> pd.DataFrame:
    """Return the table showing result data

    Each row is indexed by the number of its object, as shown in the signal and
    image lists, and starts with the title of the object, its region of interest
    (when results have ROIs) and the analysis function. Comparison columns are
    added when the table gathers the results of several objects.

    Args:
        rdata: Result data to show
        title_renderer: Callback rendering the references of object titles (e.g.
         as source titles, see the "References in result titles" setting). Titles
         are shown as stored when None.

    Returns:
        Table of the results
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        # Generate dataframes with visible columns only
        # Use the object-level visible_only parameter for cleaner implementation
        dfs = [result.to_dataframe(visible_only=True) for result in rdata.results]

        # Combine all dataframes
        df = pd.concat(dfs, ignore_index=True)

        # Add comparison columns if we have multiple results of the same kind
        if len(dfs) > 1:
            df = _add_comparison_columns_to_dataframe(df, rdata)

    # Remove roi_index column for display (not needed in the GUI)
    if "roi_index" in df.columns:
        df = df.drop(columns=["roi_index"])

    rows = rdata.rows
    render = title_renderer or str
    row_columns = {_("Object"): [render(row.title) for row in rows]}
    if any(row.roi_title for row in rows):
        row_columns[_("ROI")] = [row.roi_title for row in rows]
    row_columns[_("Function")] = [row.func_name for row in rows]
    for position, (name, values) in enumerate(row_columns.items()):
        df.insert(position, name, values, allow_duplicates=True)
    df.index = pd.Index([row.number for row in rows])
    return df


def show_resultdata(
    parent: QWidget,
    rdata: ResultData,
    object_name: str = "",
    title_renderer: Callable[[str], str] | None = None,
) -> None:
    """Show result data in a DataFrame editor window

    Args:
        parent: Parent widget
        rdata: Result data to show
        object_name: Optional object name for the dialog
        title_renderer: Callback rendering the references of object titles (see
         :func:`build_resultdata_dataframe`)
    """
    df = build_resultdata_dataframe(rdata, title_renderer)
    dlg = DataFrameEditor(parent)
    dlg.setup_and_check(
        df,
        _("Results") + f" ({rdata.category})",
        readonly=True,
        add_title_suffix=False,
    )
    if object_name:
        dlg.setObjectName(object_name)
    dlg.resize(750, 300)
    exec_dialog(dlg)


def _add_comparison_columns_to_dataframe(
    df: pd.DataFrame, rdata: ResultData
) -> pd.DataFrame:
    """Add comparison columns to dataframe with ROI-aware grouping.

    For each original column, adds one comparison column showing the difference
    between the current row and the corresponding reference row.

    Args:
        df: Combined DataFrame with all results
        rdata: ResultData containing the rows of the results

    Returns:
        DataFrame with comparison columns added (one Δ column per original column)
    """
    # Build signal/image groups:
    # list of (object_id, start_row, end_row) for each signal/image
    obj_groups = []
    current_obj_id = None
    group_start = 0

    for i, row in enumerate(rdata.rows):
        obj_id = row.uuid
        if obj_id != current_obj_id:
            # New signal group
            if current_obj_id is not None:
                # Close previous group
                obj_groups.append((current_obj_id, group_start, i - 1))
            current_obj_id = obj_id
            group_start = i

    # Close the last group
    if current_obj_id is not None:
        obj_groups.append((current_obj_id, group_start, len(rdata.rows) - 1))

    # If we only have one signal group, no need for comparisons
    if len(obj_groups) <= 1:
        return df

    # Use the first signal group as reference
    reference_group = obj_groups[0]
    _ref_obj_id, reference_start, reference_end = reference_group

    # Get columns to compare (exclude roi_index)
    cols_to_compare = [col for col in df.columns if col != "roi_index"]

    # Create new dataframe with original columns plus one comparison column per
    # original column
    result_df = df.copy()

    # Add comparison columns - one per original column
    for col in cols_to_compare:
        comparison_col_name = f"Δ({col})"
        comparison_values = []

        # For each row in the entire dataframe
        for row_idx in range(len(df)):
            # Find which group this row belongs to
            row_group_idx = None
            for group_idx, (obj_id, start, end) in enumerate(obj_groups):
                if start <= row_idx <= end:
                    row_group_idx = group_idx
                    break

            if row_group_idx == 0:
                # Reference group - no comparison needed
                comparison_values.append("")
            elif row_group_idx is not None:
                # Non-reference group - calculate comparison with corresponding
                # reference row
                group_start = obj_groups[row_group_idx][1]
                ref_row_idx = reference_start + (row_idx - group_start)
                if ref_row_idx <= reference_end:
                    ref_val = df.iloc[ref_row_idx][col]
                    curr_val = df.iloc[row_idx][col]
                    comparison_values.append(
                        _compute_comparison_value(ref_val, curr_val)
                    )
                else:
                    comparison_values.append("")
            else:
                # Should not happen, but handle gracefully
                comparison_values.append("")

        # Insert comparison column right after the original column
        col_idx = result_df.columns.get_loc(col)
        result_df.insert(col_idx + 1, comparison_col_name, comparison_values)

    return result_df


def _compute_comparison_value(ref_val, curr_val) -> str:
    """Compute a comparison value between reference and current values.

    Args:
        ref_val: Reference value
        curr_val: Current value to compare

    Returns:
        String representation of the comparison
    """
    # Handle different data types
    if pd.isna(ref_val) or pd.isna(curr_val):
        return "N/A"
    if isinstance(ref_val, str) or isinstance(curr_val, str):
        # String comparison
        return "=" if str(ref_val) == str(curr_val) else "≠"
    if isinstance(ref_val, (int, float, np.integer, np.floating)) and isinstance(
        curr_val, (int, float, np.integer, np.floating)
    ):
        # Numeric comparison - show difference
        diff = curr_val - ref_val
        # For integers, check exact equality; for floats, use small tolerance
        if isinstance(ref_val, (int, np.integer)) and isinstance(
            curr_val, (int, np.integer)
        ):
            tolerance = 0
        else:
            tolerance = 1e-10

        if abs(diff) <= tolerance:
            return "="

        # Format the difference with appropriate sign
        sign = "+" if diff > 0 else ""
        return f"{sign}{diff:.4g}"

    # Default comparison
    return "=" if ref_val == curr_val else "≠"


def resultadapter_to_html(
    adapter: BaseResultAdapter | list[BaseResultAdapter],
    obj: SignalObj | ImageObj,
    visible_only: bool = True,
    transpose_single_row: bool = True,
    max_cells: int | None = None,
    **kwargs,
) -> str:
    """Convert a result adapter to HTML format

    Args:
        adapter: Adapter to convert, or list of adapters to concatenate
        obj: Object associated to the adapter
        visible_only: If True, include only visible headers based on display
         preferences. Default is False.
        transpose_single_row: If True, transpose the table when there's only one row
        max_cells: Maximum number of table cells (rows × columns) to display per
         result. If None, use the configuration value. If a result has more cells,
         it will be truncated with a notice.
        **kwargs: Additional arguments passed to DataFrame.to_html()

    Returns:
        HTML representation of the adapter
    """
    if not isinstance(adapter, BaseResultAdapter) and not all(
        isinstance(adp, BaseResultAdapter) for adp in adapter
    ):
        raise ValueError(
            "Adapter must be a BaseResultAdapter "
            "or a list of BaseResultAdapter instances"
        )

    # Get max_cells from config if not provided
    if max_cells is None:
        max_cells = Conf.max_cells_in_label.get(100)

    if isinstance(adapter, BaseResultAdapter):
        # Get the dataframe FIRST to check truncation needs
        df = adapter.to_dataframe(visible_only=visible_only)

        # Remove roi_index column for display calculations
        display_df = df.drop(columns=["roi_index"]) if "roi_index" in df.columns else df

        # If this is a marker result (XY/X/Y_MARKERS) and the user opted in,
        # prepend a "marker label" column so each row in the displayed table
        # can be matched with the cross / dashed cursor drawn on the plot
        # (XY markers use numeric labels ``#1, #2, ...``; axis markers use
        # alphabetic labels ``a, b, c, ...``). Forces the fast HTML path
        # below to honor the injected column (the standard ``adapter.to_html``
        # path does not see DataFrame mutations made here).
        marker_labels_injected = False
        result = adapter.result
        if (  # pylint: disable=too-many-boolean-expressions
            Conf.show_marker_labels_in_table.get(True)
            and hasattr(result, "is_xy_markers")
            and (
                result.is_xy_markers()
                or result.is_x_markers()
                or (hasattr(result, "is_y_markers") and result.is_y_markers())
            )
        ):
            if result.is_xy_markers():
                marker_col = [f"#{i + 1}" for i in range(len(display_df))]
            else:
                marker_col = [alpha_label(i) for i in range(len(display_df))]
            display_df = display_df.copy()
            display_df.insert(0, _("Marker"), marker_col)
            marker_labels_injected = True

        # For merged labels, limit display columns for readability
        max_display_cols = Conf.max_cols_in_label.get(20)
        num_cols = len(display_df.columns)
        cols_truncated = num_cols > max_display_cols

        if cols_truncated:
            display_df = display_df.iloc[:, :max_display_cols]
            num_cols = max_display_cols

        # Calculate number of cells (rows × columns)
        num_rows = len(df)
        num_cells = num_rows * num_cols

        # Check if truncation is needed BEFORE calling to_html()
        if num_cells > max_cells or cols_truncated or marker_labels_injected:
            # Calculate how many rows we can display given max_cells
            max_rows = max(1, max_cells // num_cols) if num_cols > 0 else num_rows

            # Truncate to max_rows and make a copy to avoid SettingWithCopyWarning
            df_truncated = display_df.head(max_rows).copy()

            # Generate HTML directly from truncated DataFrame for performance
            # This is MUCH faster than calling adapter.to_html() on full data
            html_kwargs = {"border": 0}
            if marker_labels_injected:
                # Hide pandas' numeric index since the injected "Marker"
                # column already provides per-row identification.
                html_kwargs["index"] = False
            html_kwargs.update(kwargs)

            # Format numeric columns efficiently
            for col in df_truncated.select_dtypes(include=["number"]).columns:
                df_truncated[col] = df_truncated[col].map(
                    lambda x: f"{x:.3g}" if pd.notna(x) else x
                )

            text = f'<u><b style="color: #5294e2">{adapter.result.title}</b></u>:'
            text += df_truncated.to_html(**html_kwargs)

            # Add truncation notice
            omitted_parts = []
            if num_rows > max_rows:
                omitted_parts.append(_("%d more rows") % (num_rows - max_rows))
            if cols_truncated:
                num_omitted_cols = len(df.columns) - max_display_cols
                omitted_parts.append(_("%d more columns") % num_omitted_cols)
            if omitted_parts:
                omitted_str = _("%s omitted") % ", ".join(omitted_parts)
                text += f"<p><i>... ({omitted_str})</i></p>"

            return text

        # No truncation needed, use the standard adapter.to_html() method
        return adapter.to_html(
            obj=obj,
            visible_only=visible_only,
            transpose_single_row=transpose_single_row,
            **kwargs,
        )

    # For lists of adapters, recursively process each one
    return "<hr>".join(
        [
            resultadapter_to_html(
                res, obj, visible_only, transpose_single_row, max_cells
            )
            for res in adapter
        ]
    )
