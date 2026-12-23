# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Results tables: each row gives the number of its object (as shown in the signal
and image lists, and used by ``dl[number]``), the object title, the region of
interest and the analysis function.
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

import numpy as np
import sigima.proc.signal as sips
from sigima.objects import SignalObj, create_signal, create_signal_roi

from datalab.adapters_metadata.common import (
    build_resultdata_dataframe,
    create_adapter,
    create_resultdata_dict,
)
from datalab.config import _
from datalab.objectmodel import ObjectModel, get_title_reference, get_uuid


def add_stats(obj: SignalObj) -> None:
    """Compute the statistics of a signal, and store them in its metadata"""
    create_adapter(sips.stats(obj)).add_to(obj)


def create_signals(model: ObjectModel, *titles: str) -> list[SignalObj]:
    """Create signals and add them to a new group of a model"""
    x = np.linspace(0.0, 10.0, 101)
    signals = [create_signal(title, x, np.sin(x) + i) for i, title in enumerate(titles)]
    group = model.add_group(f"Group {len(model.get_groups()) + 1}")
    model.add_objects(signals, get_uuid(group))
    return signals


def test_results_table_rows() -> None:
    """Rows are indexed by object numbers, and start with the object title and the
    function, followed by the results and their comparison columns."""
    model = ObjectModel("gs")
    sig1, _sig2 = create_signals(model, "Signal 1", "Signal 2")
    (sig3,) = create_signals(model, "Signal 3")
    for sig in (sig1, sig3):
        add_stats(sig)
    (rdata,) = create_resultdata_dict([sig1, sig3]).values()
    df = build_resultdata_dataframe(rdata)
    assert df.index.tolist() == [1, 3]
    assert df.columns[:2].tolist() == [_("Object"), _("Function")]
    assert df[_("Object")].tolist() == ["Signal 1", "Signal 3"]
    assert df[_("Function")].tolist() == ["stats", "stats"]
    assert any(str(column).startswith("Δ(") for column in df.columns)
    assert "roi_index" not in df.columns


def test_results_table_rois_and_titles() -> None:
    """With regions of interest, each row gives its ROI; object titles may be
    rendered (e.g. with source titles instead of references)."""
    model = ObjectModel("gs")
    (source,) = create_signals(model, "Source")
    (sig,) = create_signals(model, f"derivative({get_title_reference(source)})")
    sig.roi = create_signal_roi([[1.0, 3.0], [5.0, 8.0]])
    add_stats(sig)
    (rdata,) = create_resultdata_dict([sig]).values()
    df = build_resultdata_dataframe(
        rdata, lambda title: title.replace(get_title_reference(source), "Source")
    )
    # Statistics are computed on the whole signal, then on each ROI
    assert df.index.tolist() == [2, 2, 2]
    assert df.columns[:3].tolist() == [_("Object"), _("ROI"), _("Function")]
    assert df[_("Object")].tolist() == ["derivative(Source)"] * 3
    assert df[_("ROI")].tolist() == [
        "",
        sig.roi.get_single_roi_title(0),
        sig.roi.get_single_roi_title(1),
    ]
