# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
View images side-by-side test
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...
# guitest: show

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import sigima.objects
from plotpy.items import AnnotatedRectangle

from datalab.gui.panel import base as panelbase
from datalab.tests import datalab_test_app_context


def test_view_images_side_by_side() -> None:
    """Test viewing multiple images side-by-side."""
    with datalab_test_app_context() as win:
        panel = win.imagepanel

        # Create several test images with different content
        for i in range(5):
            x = np.linspace(-5, 5, 100)
            y = np.linspace(-5, 5, 100)
            xx, yy = np.meshgrid(x, y)

            # Different patterns for each image
            if i == 0:
                data = np.exp(-(xx**2 + yy**2) / (2 * (i + 1)))
            elif i == 1:
                data = np.sin(xx) * np.cos(yy)
            elif i == 2:
                data = np.abs(xx) + np.abs(yy)
            elif i == 3:
                data = xx**2 - yy**2
            else:
                data = np.random.randn(100, 100)

            image = sigima.objects.create_image(f"Test Image {i + 1}", data)
            if i == 0:
                image.roi = sigima.objects.create_image_roi("rectangle", [1, 1, 5, 5])
                image.set_annotations(
                    [
                        sigima.objects.annotation_to_dict(
                            sigima.objects.RectangleAnnotation(
                                x=1, y=1, width=2, height=2, title="Annotation"
                            )
                        )
                    ]
                )
            panel.add_object(image)

        # Select all images (1 to 5)
        panel.objview.select_objects(list(range(1, 6)))

        def check_dialog(dialog):
            plots = dialog.get_plots()
            assert len(plots) == 5
            shapes = [
                [
                    item
                    for item in plot.get_items()
                    if isinstance(item, AnnotatedRectangle)
                ]
                for plot in plots
            ]
            assert [len(items) for items in shapes] == [2, 0, 0, 0, 0]
            assert all(item.is_readonly() for item in shapes[0])
            assert any(item.title().text() == "Annotation" for item in shapes[0])
            return exec_dialog(dialog)

        exec_dialog = panelbase.exec_dialog
        with patch.object(panelbase, "exec_dialog", side_effect=check_dialog):
            panel.view_images_side_by_side()


if __name__ == "__main__":
    test_view_images_side_by_side()
