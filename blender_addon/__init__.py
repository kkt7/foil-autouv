from __future__ import annotations

from . import checker, island_picker, operators, overlays, properties, seam_paint, ui, uv_viewport_edit


def register() -> None:
    properties.register()
    checker.register()
    overlays.register()
    operators.register()
    island_picker.register()
    seam_paint.register()
    uv_viewport_edit.register()
    ui.register()


def unregister() -> None:
    ui.unregister()
    uv_viewport_edit.unregister()
    seam_paint.unregister()
    island_picker.unregister()
    operators.unregister()
    overlays.unregister()
    checker.unregister()
    properties.unregister()
