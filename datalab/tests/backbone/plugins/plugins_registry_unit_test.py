# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Unit tests for stable plugin identity and registry lookups."""

from __future__ import annotations

import dataclasses
import importlib
import os.path as osp
import pkgutil
import sys
import textwrap
from collections.abc import Iterator
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import ModuleType

import pytest

from datalab.config import Conf
from datalab.plugins import (
    PluginBase,
    PluginCapability,
    PluginInfo,
    PluginRegistry,
    discover_plugins,
    migrate_enabled_plugin_ids,
)
from datalab.plugins import base as plugin_base
from datalab.plugins.examples import PluginExample
from datalab.plugins.recipes import RecipeDescriptor, RecipeOutcome
from datalab.plugins.store import InstalledPluginStore
from datalab.plugins.tiles import WelcomeTile
from datalab.plugins.tools import PluginTool


@pytest.fixture(autouse=True)
def preserve_plugin_registry() -> Iterator[None]:
    """Restore global plugin registry state after each unit test."""
    plugin_classes = list(PluginRegistry.get_plugin_classes())
    plugin_instances = list(PluginRegistry.get_plugins())
    discovery_errors = PluginRegistry.get_discovery_errors()
    failed_plugins = PluginRegistry.get_failed_plugins()
    traceback_log_available = Conf.traceback_log_available.get()
    try:
        yield
    finally:
        PluginRegistry.clear_plugin_classes()
        PluginRegistry.get_plugin_classes().extend(plugin_classes)
        PluginRegistry.get_plugins().clear()
        PluginRegistry.get_plugins().extend(plugin_instances)
        PluginRegistry.clear_discovery_errors()
        for tb_text in discovery_errors:
            PluginRegistry.add_discovery_error(tb_text)
        PluginRegistry.clear_failed_plugins()
        for failed_plugin in failed_plugins:
            PluginRegistry.add_failed_plugin(
                failed_plugin.name,
                failed_plugin.filepath,
                failed_plugin.traceback,
                failed_plugin.source,
            )
        Conf.traceback_log_available.set(traceback_log_available)


def create_plugin_class(
    class_name: str,
    module_name: str,
    *,
    plugin_id: str | None,
    display_name: str,
) -> type[PluginBase]:
    """Create an isolated concrete plugin class for registry tests."""

    def create_actions(self: PluginBase) -> None:  # pylint: disable=unused-argument
        """Dummy action creation method for test plugin."""

    return type(
        class_name,
        (PluginBase,),
        {
            "__module__": module_name,
            "PLUGIN_INFO": PluginInfo(id=plugin_id, name=display_name),
            "create_actions": create_actions,
        },
    )


def test_legacy_plugin_identity_and_name_lookup() -> None:
    """Legacy plugins get a deterministic ID and retain name lookup."""
    plugin_class = create_plugin_class(
        "LegacyPlugin",
        "datalab_legacy_plugin",
        plugin_id=None,
        display_name="Legacy display name",
    )
    plugin = plugin_class()

    assert plugin.plugin_id == "datalab_legacy_plugin.LegacyPlugin"
    assert plugin.info.id is None

    PluginRegistry.register_plugin(plugin)

    assert PluginRegistry.get_plugin(plugin.plugin_id) is plugin
    assert PluginRegistry.get_plugin("Legacy display name") is plugin
    assert PluginRegistry.get_plugin(plugin_class) is plugin


def test_plugin_capabilities_are_typed_and_immutable() -> None:
    """Capabilities use stable enum values and immutable plugin metadata."""
    info = PluginInfo(
        id="org.example.application",
        name="Application plugin",
        capabilities=(
            PluginCapability.APPLICATION,
            PluginCapability.PROCESSING,
        ),
    )

    assert isinstance(info.capabilities, frozenset)
    assert info.capabilities == frozenset(
        {PluginCapability.APPLICATION, PluginCapability.PROCESSING}
    )
    assert PluginInfo(name="Legacy plugin").capabilities == frozenset()

    with pytest.raises(TypeError, match="PluginCapability"):
        PluginInfo(name="Invalid plugin", capabilities={"processing"})


def test_blank_plugin_id_is_rejected_at_declaration() -> None:
    """A blank plugin ID fails fast instead of silently falling back."""
    with pytest.raises(ValueError, match="non-blank"):
        PluginInfo(id="", name="Blank ID plugin")
    with pytest.raises(ValueError, match="non-blank"):
        PluginInfo(id="   ", name="Whitespace ID plugin")


def test_plugin_documentation_url_is_explicit_and_web_safe() -> None:
    """Application documentation uses an optional absolute HTTP(S) URL."""
    url = "https://example.org/plugin/docs"

    assert (
        PluginInfo(name="Documented plugin", documentation_url=url).documentation_url
        == url
    )
    assert PluginInfo(name="Undocumented plugin").documentation_url is None

    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        PluginInfo(name="Local documentation", documentation_url="docs/index.html")
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        PluginInfo(name="File documentation", documentation_url="file:///tmp/docs")
    with pytest.raises(TypeError, match="string or None"):
        PluginInfo(name="Invalid documentation", documentation_url=42)


def test_entry_point_discovers_plugin_class_once_with_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installed entry point registers its plugin class exactly once."""
    plugin_class = create_plugin_class(
        "InstalledPlugin",
        "installed_plugin",
        plugin_id="org.example.installed",
        display_name="Installed plugin",
    )
    PluginRegistry.clear_plugin_classes()

    class EntryPoint:
        """Minimal importlib.metadata entry-point test double."""

        name = "installed-plugin"
        value = "installed_plugin:InstalledPlugin"

        @staticmethod
        def load() -> type[PluginBase]:
            """Return the installed plugin class after simulating import."""
            PluginRegistry.get_plugin_classes().append(plugin_class)
            return plugin_class

    class EntryPoints(list):
        """Entry-point collection supporting the modern selection API."""

        def select(self, *, group: str):
            """Select entry points belonging to the DataLab plugin group."""
            assert group == "datalab.plugins"
            return self

    monkeypatch.setattr(
        "datalab.plugins.base.importlib_metadata.entry_points",
        lambda: EntryPoints([EntryPoint()]),
    )
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    discovered = discover_plugins()

    assert not discovered
    assert PluginRegistry.get_plugin_classes() == [plugin_class]
    assert getattr(plugin_class, "__plugin_discovery_sources__") == (
        "entry point 'installed-plugin' (installed_plugin:InstalledPlugin)",
    )


def test_real_distribution_entry_point_is_discovered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Importlib metadata discovers a plugin from installed-package metadata."""
    module_name = "installed_entry_point_probe"
    (tmp_path / f"{module_name}.py").write_text(
        textwrap.dedent(
            """
            from datalab.plugins import PluginBase, PluginInfo


            class InstalledProbe(PluginBase):
                PLUGIN_INFO = PluginInfo(
                    id="org.example.installed-probe",
                    name="Installed probe",
                )

                def create_actions(self):
                    pass
            """
        ),
        encoding="utf-8",
    )
    dist_info = tmp_path / "installed_entry_point_probe-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: installed-entry-point-probe\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        f"[datalab.plugins]\ninstalled-probe = {module_name}:InstalledProbe\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)
    distribution = next(importlib_metadata.distributions(path=[str(tmp_path)]))
    entry_points = list(distribution.entry_points)
    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points", lambda: entry_points
    )
    PluginRegistry.clear_plugin_classes()
    sys.modules.pop(module_name, None)
    importlib.invalidate_caches()
    try:
        discovered = discover_plugins()

        assert all(isinstance(module, ModuleType) for module in discovered)
        assert len(PluginRegistry.get_plugin_classes()) == 1
        plugin_class = PluginRegistry.get_plugin_classes()[0]
        assert plugin_class.get_plugin_id() == "org.example.installed-probe"
        assert plugin_class.__plugin_discovery_sources__ == (
            "entry point 'installed-probe' "
            "(installed_entry_point_probe:InstalledProbe)",
        )
    finally:
        sys.modules.pop(module_name, None)


def test_shared_entry_point_module_is_reloaded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple entry points from one module trigger a single hot reload."""
    module_name = "shared_entry_point_module"
    module = ModuleType(module_name)
    first_plugin_class = create_plugin_class(
        "FirstPlugin",
        module_name,
        plugin_id="org.example.shared.first",
        display_name="First shared plugin",
    )
    second_plugin_class = create_plugin_class(
        "SecondPlugin",
        module_name,
        plugin_id="org.example.shared.second",
        display_name="Second shared plugin",
    )
    module.FirstPlugin = first_plugin_class
    module.SecondPlugin = second_plugin_class
    PluginRegistry.clear_plugin_classes()

    class EntryPoint:
        """Entry point resolving one class from the shared module."""

        def __init__(self, name: str, class_name: str):
            """Initialize an entry point targeting one class."""
            self.name = name
            self.value = f"{module_name}:{class_name}"
            self.module = module_name
            self.class_name = class_name

        def load(self) -> type[PluginBase]:
            """Load the targeted class from the shared module."""
            return getattr(module, self.class_name)

    reload_count = 0

    def reload_module(loaded_module: ModuleType) -> ModuleType:
        """Count and return the shared module reload."""
        nonlocal reload_count
        assert loaded_module is module
        reload_count += 1
        return module

    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points",
        lambda: [
            EntryPoint("first-plugin", "FirstPlugin"),
            EntryPoint("second-plugin", "SecondPlugin"),
        ],
    )
    monkeypatch.setattr("datalab.plugins.base.importlib.reload", reload_module)
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)
    try:
        discover_plugins()
    finally:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module

    assert reload_count == 1
    assert PluginRegistry.get_plugin_classes() == [
        first_plugin_class,
        second_plugin_class,
    ]


def test_entry_point_metadata_failure_preserves_convention_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreadable package metadata does not suppress local plugin discovery."""
    module_name = "datalab_metadata_fallback"
    module = ModuleType(module_name)
    module.__file__ = __file__

    def entry_points():
        """Simulate unreadable installed distribution metadata."""
        raise RuntimeError("unreadable distribution metadata")

    def import_module(name: str) -> ModuleType:
        """Import the convention plugin after metadata discovery fails."""
        assert name == module_name
        create_plugin_class(
            "ConventionFallbackPlugin",
            module_name,
            plugin_id="org.example.convention-fallback",
            display_name="Convention fallback plugin",
        )
        return module

    PluginRegistry.clear_plugin_classes()
    monkeypatch.setattr(
        "datalab.plugins.base.importlib_metadata.entry_points", entry_points
    )
    monkeypatch.setattr(
        "datalab.plugins.base.pkgutil.iter_modules",
        lambda: [(importlib.machinery.PathFinder, module_name, False)],
    )
    monkeypatch.setattr("datalab.plugins.base.importlib.import_module", import_module)
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    assert discover_plugins() == [module]
    assert len(PluginRegistry.get_plugin_classes()) == 1
    failed_plugin = PluginRegistry.get_failed_plugins()[0]
    assert failed_plugin.name == "datalab.plugins"
    assert failed_plugin.source == "entry point group 'datalab.plugins'"
    assert "unreadable distribution metadata" in failed_plugin.traceback


def test_invalid_plugin_id_is_rejected_during_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed stable IDs are diagnosed before plugin configuration opens."""
    plugin_class = create_plugin_class(
        "InvalidIdPlugin",
        "invalid_id_plugin",
        plugin_id="org.example.valid",
        display_name="Invalid ID plugin",
    )
    # Bypass declaration-time validation to exercise the discovery-time guard
    plugin_class.PLUGIN_INFO.id = " "
    PluginRegistry.clear_plugin_classes()

    class EntryPoint:
        """Entry point exposing the malformed plugin class."""

        name = "invalid-id-plugin"
        value = "invalid_id_plugin:InvalidIdPlugin"

        @staticmethod
        def load() -> type[PluginBase]:
            """Return the plugin class with malformed metadata."""
            return plugin_class

    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points", lambda: [EntryPoint()]
    )
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    discover_plugins()

    assert not PluginRegistry.get_plugin_classes()
    failed_plugin = PluginRegistry.get_failed_plugins()[0]
    assert failed_plugin.name == "InvalidIdPlugin"
    assert "Plugin ID not set" in failed_plugin.traceback
    assert failed_plugin.source == (
        "entry point 'invalid-id-plugin' (invalid_id_plugin:InvalidIdPlugin)"
    )


def test_broken_entry_point_does_not_abort_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken installed plugin is recorded without blocking other plugins."""

    class BrokenEntryPoint:
        """Entry point that fails while importing third-party code."""

        name = "broken-plugin"
        value = "broken_plugin:BrokenPlugin"

        @staticmethod
        def load() -> type[PluginBase]:
            """Raise the third-party import failure."""
            raise RuntimeError("broken entry point")

    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points", lambda: [BrokenEntryPoint()]
    )
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    assert not discover_plugins()
    failed_plugin = PluginRegistry.get_failed_plugins()[0]
    assert failed_plugin.name == "broken-plugin"
    assert failed_plugin.source == (
        "entry point 'broken-plugin' (broken_plugin:BrokenPlugin)"
    )
    assert "broken entry point" in failed_plugin.traceback


def test_entry_point_id_collision_rejects_all_contributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct entry-point targets with one stable ID are all rejected."""
    first_class = create_plugin_class(
        "FirstInstalledPlugin",
        "first_installed_plugin",
        plugin_id="org.example.collision",
        display_name="First installed plugin",
    )
    second_class = create_plugin_class(
        "SecondInstalledPlugin",
        "second_installed_plugin",
        plugin_id="org.example.collision",
        display_name="Second installed plugin",
    )
    PluginRegistry.clear_plugin_classes()

    class EntryPoint:
        """Minimal entry point returning one configured plugin class."""

        def __init__(self, name: str, value: str, plugin_class: type[PluginBase]):
            """Initialize an entry point with its target class."""
            self.name = name
            self.value = value
            self.plugin_class = plugin_class

        def load(self) -> type[PluginBase]:
            """Return the configured plugin class."""
            return self.plugin_class

    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points",
        lambda: [
            EntryPoint(
                "first-plugin",
                "first_installed_plugin:FirstInstalledPlugin",
                first_class,
            ),
            EntryPoint(
                "second-plugin",
                "second_installed_plugin:SecondInstalledPlugin",
                second_class,
            ),
        ],
    )
    monkeypatch.setattr("datalab.plugins.base.pkgutil.iter_modules", lambda: [])
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    discover_plugins()

    assert not PluginRegistry.get_plugin_classes()
    failed_plugins = PluginRegistry.get_failed_plugins()
    assert {failed.name for failed in failed_plugins} == {
        "FirstInstalledPlugin",
        "SecondInstalledPlugin",
    }
    assert all("org.example.collision" in failed.traceback for failed in failed_plugins)
    assert {failed.source for failed in failed_plugins} == {
        "entry point 'first-plugin' (first_installed_plugin:FirstInstalledPlugin)",
        "entry point 'second-plugin' (second_installed_plugin:SecondInstalledPlugin)",
    }


def test_same_target_from_entry_point_and_convention_is_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same target discovered twice retains both sources without collision."""
    entry_point_class = create_plugin_class(
        "SharedPlugin",
        "datalab_shared_plugin",
        plugin_id="org.example.shared",
        display_name="Shared plugin",
    )
    PluginRegistry.clear_plugin_classes()

    class EntryPoint:
        """Entry point targeting the convention-discovered module."""

        name = "shared-plugin"
        value = "datalab_shared_plugin:SharedPlugin"

        @staticmethod
        def load() -> type[PluginBase]:
            """Return the class also discovered by module convention."""
            return entry_point_class

    module_name = "datalab_shared_plugin"
    module = ModuleType(module_name)
    module.__file__ = __file__

    def import_module(name: str) -> ModuleType:
        """Simulate re-importing the plugin through module convention."""
        assert name == module_name
        create_plugin_class(
            "SharedPlugin",
            module_name,
            plugin_id="org.example.shared",
            display_name="Shared plugin",
        )
        return module

    monkeypatch.setattr(
        "datalab.plugins.base._get_plugin_entry_points", lambda: [EntryPoint()]
    )
    monkeypatch.setattr(
        "datalab.plugins.base.pkgutil.iter_modules",
        lambda: [(importlib.machinery.PathFinder, module_name, False)],
    )
    monkeypatch.setattr("datalab.plugins.base.importlib.import_module", import_module)
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)

    discovered = discover_plugins()

    assert discovered == [module]
    assert len(PluginRegistry.get_plugin_classes()) == 1
    plugin_class = PluginRegistry.get_plugin_classes()[0]
    assert getattr(plugin_class, "__plugin_discovery_sources__") == (
        "entry point 'shared-plugin' (datalab_shared_plugin:SharedPlugin)",
        "module convention 'datalab_shared_plugin'",
    )


def test_registry_rejects_id_collisions_not_display_name_collisions() -> None:
    """Stable IDs are unique while duplicate display names are non-structural."""
    first_class = create_plugin_class(
        "FirstPlugin",
        "datalab_first_plugin",
        plugin_id="org.example.first",
        display_name="Shared display name",
    )
    second_class = create_plugin_class(
        "SecondPlugin",
        "datalab_second_plugin",
        plugin_id="org.example.second",
        display_name="Shared display name",
    )
    duplicate_id_class = create_plugin_class(
        "DuplicateIdPlugin",
        "datalab_duplicate_id_plugin",
        plugin_id="org.example.first",
        display_name="Another display name",
    )
    first = first_class()
    second = second_class()

    PluginRegistry.register_plugin(first)
    PluginRegistry.register_plugin(second)

    assert PluginRegistry.get_plugin("org.example.first") is first
    assert PluginRegistry.get_plugin("org.example.second") is second
    assert PluginRegistry.get_plugin("Shared display name") is None

    with pytest.raises(ValueError, match="org.example.first"):
        PluginRegistry.register_plugin(duplicate_id_class())


def test_enabled_plugin_names_migrate_to_ids_without_losing_unknowns() -> None:
    """Legacy names migrate idempotently while unavailable plugins are retained."""
    first_class = create_plugin_class(
        "FirstPlugin",
        "datalab_first_plugin",
        plugin_id="org.example.first",
        display_name="Shared display name",
    )
    second_class = create_plugin_class(
        "SecondPlugin",
        "datalab_second_plugin",
        plugin_id="org.example.second",
        display_name="Shared display name",
    )
    enabled_plugins = [
        "Shared display name",
        "org.example.first",
        "temporarily.unavailable",
    ]

    migrated_plugins = migrate_enabled_plugin_ids(
        enabled_plugins, [first_class, second_class]
    )

    assert migrated_plugins == [
        "org.example.first",
        "org.example.second",
        "temporarily.unavailable",
    ]
    assert (
        migrate_enabled_plugin_ids(migrated_plugins, [first_class, second_class])
        == migrated_plugins
    )
    assert migrate_enabled_plugin_ids(None, [first_class, second_class]) is None


def test_unregister_all_plugins_continues_after_hook_error() -> None:
    """Bulk unregistration leaves the registry coherent after a hook error."""
    unregistered_plugin_ids: list[str] = []

    def unregister_hooks(self: PluginBase) -> None:
        unregistered_plugin_ids.append(self.plugin_id)
        if self.plugin_id == "org.example.failing":
            raise RuntimeError("unregister hook failed")

    failing_class = create_plugin_class(
        "FailingPlugin",
        "datalab_failing_plugin",
        plugin_id="org.example.failing",
        display_name="Failing plugin",
    )
    succeeding_class = create_plugin_class(
        "SucceedingPlugin",
        "datalab_succeeding_plugin",
        plugin_id="org.example.succeeding",
        display_name="Succeeding plugin",
    )
    failing_class.unregister_hooks = unregister_hooks
    succeeding_class.unregister_hooks = unregister_hooks
    failing_plugin = failing_class()
    succeeding_plugin = succeeding_class()
    main = object()
    failing_plugin.register(main)
    succeeding_plugin.register(main)

    with pytest.raises(RuntimeError, match="unregister hook failed"):
        PluginRegistry.unregister_all_plugins()

    assert unregistered_plugin_ids == [
        "org.example.failing",
        "org.example.succeeding",
    ]
    assert not PluginRegistry.get_plugins()
    assert not failing_plugin.is_registered()
    assert not succeeding_plugin.is_registered()


def test_plugin_registration_rollback_on_hook_abort() -> None:
    """An interrupted registration leaves neither instance nor stale state."""

    class RegistrationAbort(BaseException):
        """Custom exception to simulate a registration abort."""

    plugin_class = create_plugin_class(
        "InterruptedPlugin",
        "datalab_interrupted_plugin",
        plugin_id="org.example.interrupted",
        display_name="Interrupted plugin",
    )

    def register_hooks(self: PluginBase) -> None:
        raise RegistrationAbort

    plugin_class.register_hooks = register_hooks
    plugin = plugin_class()

    with pytest.raises(RegistrationAbort):
        plugin.register(object())

    assert PluginRegistry.get_plugin(plugin.plugin_id) is None
    assert not plugin.is_registered()
    assert plugin.main is None
    assert plugin.proxy is None


DECLARATIONS_PLUGIN_ID = "org.example.declarations"
DECLARATIONS_RECIPE = RecipeDescriptor(
    recipe_id=f"{DECLARATIONS_PLUGIN_ID}:check",
    plugin_version="1.1.0",
    title="Check",
    version="1.0",
    run=lambda *_args: RecipeOutcome(),
)
UNKNOWN_RECIPE_ID = f"{DECLARATIONS_PLUGIN_ID}:missing"


def create_application_plugin_class(**declarations: object) -> type[PluginBase]:
    """Create an application plugin class with one valid recipe by default.

    Args:
        declarations: class attributes replacing the default declarations
         (``RECIPES``, ``EXAMPLES``, ``RECIPE_LAUNCHERS``, ``TOOLS``,
         ``WELCOME_TILES``)
    """

    def create_actions(self: PluginBase) -> None:  # pylint: disable=unused-argument
        """Dummy action creation method for test plugin."""

    def open_editor(self: PluginBase) -> None:  # pylint: disable=unused-argument
        """Dummy tool and welcome tile launcher."""

    attributes = {
        "__module__": "datalab_declarations_plugin",
        "PLUGIN_INFO": PluginInfo(
            id=DECLARATIONS_PLUGIN_ID,
            name="Declarations plugin",
            version="1.1.0",
            capabilities=frozenset({PluginCapability.APPLICATION}),
        ),
        "RECIPES": (DECLARATIONS_RECIPE,),
        "create_actions": create_actions,
        "open_editor": open_editor,
    }
    attributes.update(declarations)
    return type("DeclarationsPlugin", (PluginBase,), attributes)


def test_plugin_registration_accepts_valid_declarations() -> None:
    """A plugin whose declarations are all valid is registered."""
    plugin_class = create_application_plugin_class(
        EXAMPLES=(
            PluginExample(
                id="demo", title="Demo", recipe_ids=(DECLARATIONS_RECIPE.recipe_id,)
            ),
        ),
        RECIPE_LAUNCHERS={DECLARATIONS_RECIPE.recipe_id: "open_editor"},
        TOOLS=(PluginTool(id="editor", title="Editor", launcher="open_editor"),),
        WELCOME_TILES=(WelcomeTile(id="start", title="Start", launcher="open_editor"),),
    )
    plugin = plugin_class()
    main = object()

    plugin.register(main)

    assert PluginRegistry.get_plugin(DECLARATIONS_PLUGIN_ID) is plugin
    assert plugin.is_registered()
    assert plugin.main is main


@pytest.mark.parametrize(
    ("declarations", "error", "match"),
    [
        pytest.param(
            {
                "RECIPES": (
                    dataclasses.replace(DECLARATIONS_RECIPE, plugin_version="1.0.0"),
                )
            },
            ValueError,
            "plugin version does not match",
            id="stale-recipe-plugin-version",
        ),
        pytest.param(
            {"RECIPES": ("not-a-recipe",)},
            TypeError,
            "RecipeDescriptor",
            id="recipe-of-wrong-type",
        ),
        pytest.param(
            {"RECIPE_LAUNCHERS": {UNKNOWN_RECIPE_ID: "open_editor"}},
            ValueError,
            "unknown recipe",
            id="launcher-of-unknown-recipe",
        ),
        pytest.param(
            {
                "EXAMPLES": (
                    PluginExample(
                        id="demo", title="Demo", recipe_ids=(UNKNOWN_RECIPE_ID,)
                    ),
                )
            },
            ValueError,
            "references unknown recipe",
            id="example-of-unknown-recipe",
        ),
        pytest.param(
            {"TOOLS": (PluginTool(id="editor", title="Editor", launcher="renamed"),)},
            ValueError,
            "is not callable",
            id="tool-launcher-not-callable",
        ),
        pytest.param(
            {"WELCOME_TILES": (WelcomeTile(id="start", title="Start", launcher="x"),)},
            ValueError,
            "is not callable",
            id="welcome-tile-launcher-not-callable",
        ),
    ],
)
def test_plugin_registration_rejects_invalid_declarations(
    declarations: dict[str, object], error: type[Exception], match: str
) -> None:
    """A plugin with invalid declarations is not registered (Issue #484).

    The Applications panel, the welcome page and the menus would otherwise fail
    on them, preventing DataLab from starting.
    """
    plugin = create_application_plugin_class(**declarations)()

    with pytest.raises(error, match=match):
        plugin.register(object())

    assert PluginRegistry.get_plugin(DECLARATIONS_PLUGIN_ID) is None
    assert not plugin.is_registered()
    assert plugin.main is None
    assert plugin.proxy is None


# --- Plugin packages found in plugin directories (Issue #411) ---------------------

FOLDER_PACKAGE_PREFIX = "datalab_folder_probe"


def write_plugin_project(
    project: Path, suffix: str, *, version: str = "1.0.0", desktop: str | None = None
) -> str:
    """Write a plugin project laid out as ``datalab-plugin create`` does.

    The project has no distribution metadata (no ``.dist-info`` or ``.egg-info``),
    as a fresh clone.

    Args:
        project: Project folder
        suffix: Suffix of the package name and of the plugin ID
        version: Plugin version
        desktop: Source of ``adapters/desktop.py`` (default: a plugin class)

    Returns:
        Package name
    """
    package = f"{FOLDER_PACKAGE_PREFIX}_{suffix}"
    root = project / "src" / package
    (root / "adapters").mkdir(parents=True)
    (root / "__init__.py").write_text(
        f'"""Qt-free package identity."""\n\nPLUGIN_ID = "org.example.{suffix}"\n',
        encoding="utf-8",
    )
    (root / "adapters" / "__init__.py").write_text(
        '"""Host adapters."""\n', encoding="utf-8"
    )
    if desktop is None:
        desktop = textwrap.dedent(
            f"""
            from datalab.plugins import PluginBase, PluginInfo

            from .. import PLUGIN_ID


            class FolderPlugin(PluginBase):
                PLUGIN_INFO = PluginInfo(
                    id=PLUGIN_ID, name="{suffix}", version="{version}"
                )

                def create_actions(self):
                    pass
            """
        )
    (root / "adapters" / "desktop.py").write_text(desktop, encoding="utf-8")
    return package


@pytest.fixture(name="plugin_folders")
def fixture_plugin_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[list[str]]:
    """Return the configured plugin directories, initially empty.

    Discovery is isolated from the user's plugins, from installed packages and
    from the rest of the environment: only the plugin directories are scanned.
    """
    configured: list[str] = []
    default_path = tmp_path / "default_plugins"
    default_path.mkdir()
    store = InstalledPluginStore(str(tmp_path / "installed_plugins"))
    iter_modules = pkgutil.iter_modules
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Edited sources must not be shadowed by bytecode of the same size and time
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(plugin_base, "get_user_plugin_paths", lambda: list(configured))
    monkeypatch.setattr(plugin_base, "PLUGINS_DEFAULT_PATH", str(default_path))
    monkeypatch.setattr(plugin_base, "OTHER_PLUGINS_PATHLIST", [])
    monkeypatch.setattr(plugin_base, "get_installed_plugin_store", lambda: store)
    monkeypatch.setattr(plugin_base, "_get_plugin_entry_points", lambda: [])
    monkeypatch.setattr(
        plugin_base.pkgutil,
        "iter_modules",
        # pylint: disable-next=protected-access
        lambda: iter_modules(plugin_base._get_plugin_search_paths()),
    )
    monkeypatch.setattr(Conf.plugins_enabled, "get", lambda: True)
    PluginRegistry.clear_plugin_classes()
    try:
        yield configured
    finally:
        for name in [
            name for name in sys.modules if name.startswith(FOLDER_PACKAGE_PREFIX)
        ]:
            del sys.modules[name]
        importlib.invalidate_caches()


def count_reloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the names of the modules reloaded by plugin discovery."""
    reloaded: list[str] = []
    reload = importlib.reload

    def reload_module(module: ModuleType) -> ModuleType:
        reloaded.append(module.__name__)
        return reload(module)

    monkeypatch.setattr(plugin_base.importlib, "reload", reload_module)
    return reloaded


def get_single_plugin_class() -> type[PluginBase]:
    """Return the only discovered plugin class."""
    plugin_classes = PluginRegistry.get_plugin_classes()
    assert len(plugin_classes) == 1, plugin_classes
    return plugin_classes[0]


@pytest.mark.parametrize("configured_folder", ["project", "src"])
def test_plugin_project_folder_is_discovered_without_installation(
    plugin_folders: list[str], tmp_path: Path, configured_folder: str
) -> None:
    """A fresh plugin project is loaded from its folder or from its ``src``."""
    project = tmp_path / "project"
    package = write_plugin_project(project, "fresh")
    source_folder = project / "src"
    desktop_name = f"{package}.adapters.desktop"
    folder = project if configured_folder == "project" else source_folder
    plugin_folders.append(str(folder))

    discovered = discover_plugins()

    assert osp.realpath(source_folder) in sys.path
    assert not [*project.rglob("*.egg-info"), *project.rglob("*.dist-info")]
    plugin_class = get_single_plugin_class()
    assert plugin_class.get_plugin_id() == "org.example.fresh"
    assert plugin_class.__module__ == desktop_name
    assert plugin_class.__plugin_discovery_sources__ == (
        f"module convention {package!r}",
    )
    assert osp.samefile(
        plugin_class.__plugin_filepath__,
        source_folder / package / "adapters" / "desktop.py",
    )
    assert [module.__name__ for module in discovered] == [package, desktop_name]
    assert not PluginRegistry.get_failed_plugins()


def test_plugins_without_desktop_module_are_discovered_as_before(
    plugin_folders: list[str], tmp_path: Path
) -> None:
    """Single files and packages without ``adapters/desktop.py`` are unchanged."""
    folder = tmp_path / "plugins"
    plugin_source = textwrap.dedent(
        """
        from datalab.plugins import PluginBase, PluginInfo


        class LocalPlugin(PluginBase):
            PLUGIN_INFO = PluginInfo(id=PLUGIN_ID, name=PLUGIN_ID)

            def create_actions(self):
                pass
        """
    )
    files = {
        f"{FOLDER_PACKAGE_PREFIX}_single.py": (
            'PLUGIN_ID = "org.example.single"\n' + plugin_source
        ),
        f"{FOLDER_PACKAGE_PREFIX}_root/__init__.py": (
            'PLUGIN_ID = "org.example.root"\n' + plugin_source
        ),
        f"{FOLDER_PACKAGE_PREFIX}_library/__init__.py": '"""Not a plugin."""\n',
        f"{FOLDER_PACKAGE_PREFIX}_flat/__init__.py": '"""Not a plugin."""\n',
        f"{FOLDER_PACKAGE_PREFIX}_flat/adapters.py": '"""Not a package."""\n',
    }
    for relative_path, source in files.items():
        path = folder / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    plugin_folders.append(str(folder))

    discover_plugins()

    assert {
        (plugin_class.get_plugin_id(), plugin_class.__module__)
        for plugin_class in PluginRegistry.get_plugin_classes()
    } == {
        ("org.example.single", f"{FOLDER_PACKAGE_PREFIX}_single"),
        ("org.example.root", f"{FOLDER_PACKAGE_PREFIX}_root"),
    }
    assert not PluginRegistry.get_failed_plugins()


def test_desktop_module_error_is_reported_without_blocking_other_plugins(
    plugin_folders: list[str], tmp_path: Path
) -> None:
    """A failing Desktop module is reported; other plugins are still loaded."""
    broken = write_plugin_project(
        tmp_path / "broken",
        "broken",
        desktop='raise ImportError("missing plugin dependency")\n',
    )
    write_plugin_project(tmp_path / "working", "working")
    plugin_folders.extend([str(tmp_path / "broken"), str(tmp_path / "working")])

    discover_plugins()

    plugin_class = get_single_plugin_class()
    assert plugin_class.get_plugin_id() == "org.example.working"
    failed_plugins = PluginRegistry.get_failed_plugins()
    assert len(failed_plugins) == 1
    failed_plugin = failed_plugins[0]
    assert failed_plugin.name == f"{broken}.adapters.desktop"
    assert failed_plugin.source == f"module convention {broken!r}"
    assert osp.samefile(
        failed_plugin.filepath,
        tmp_path / "broken" / "src" / broken / "adapters" / "desktop.py",
    )
    assert "missing plugin dependency" in failed_plugin.traceback


def test_plugin_package_reload_takes_desktop_changes_into_account(
    plugin_folders: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reloading plugins executes the edited Desktop module once."""
    project = tmp_path / "project"
    package = write_plugin_project(project, "reloaded", version="1.0.0")
    plugin_folders.append(str(project))
    discover_plugins()
    desktop = project / "src" / package / "adapters" / "desktop.py"
    desktop.write_text(
        desktop.read_text(encoding="utf-8").replace('"1.0.0"', '"2.0.0"'),
        encoding="utf-8",
    )
    reloaded = count_reloads(monkeypatch)

    # The main window clears plugin classes before discovering them again
    PluginRegistry.clear_plugin_classes()
    discover_plugins()

    plugin_class = get_single_plugin_class()
    assert plugin_class.PLUGIN_INFO.version == "2.0.0"
    assert reloaded == [package, f"{package}.adapters.desktop"]


def test_plugin_package_also_installed_is_loaded_once(
    plugin_folders: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package found by its entry point and by convention is merged."""
    project = tmp_path / "project"
    package = write_plugin_project(project, "installed")
    desktop_name = f"{package}.adapters.desktop"
    plugin_folders.append(str(project))

    class EntryPoint:
        """Installed entry point targeting the Desktop adapter of the package."""

        name = "installed-folder-plugin"
        module = desktop_name
        value = f"{desktop_name}:FolderPlugin"

        @staticmethod
        def load() -> type[PluginBase]:
            """Return the plugin class of the Desktop adapter."""
            return importlib.import_module(desktop_name).FolderPlugin

    monkeypatch.setattr(plugin_base, "_get_plugin_entry_points", lambda: [EntryPoint()])
    discover_plugins()
    reloaded = count_reloads(monkeypatch)
    PluginRegistry.clear_plugin_classes()

    discover_plugins()

    plugin_class = get_single_plugin_class()
    assert plugin_class is sys.modules[desktop_name].FolderPlugin
    assert plugin_class.__plugin_discovery_sources__ == (
        f"entry point 'installed-folder-plugin' ({desktop_name}:FolderPlugin)",
        f"module convention {package!r}",
    )
    assert reloaded == [desktop_name, package]
    assert not PluginRegistry.get_failed_plugins()


def test_plugin_search_paths_include_project_source_folders(
    plugin_folders: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only ``src`` folders holding ``datalab_*`` modules are searched, once."""
    project = tmp_path / "project"
    write_plugin_project(project, "paths")
    environment_project = tmp_path / "environment_project"
    write_plugin_project(environment_project, "environment")
    other = tmp_path / "other"
    (other / "src" / "datalab_other.egg-info").mkdir(parents=True)
    (other / "src" / "other_package").mkdir()
    (other / "src" / "other_package" / "__init__.py").write_text("", encoding="utf-8")
    missing = tmp_path / "missing"
    plugin_folders.extend(
        [str(project), str(project / "src"), str(other), str(missing)]
    )
    # Directories of the DATALAB_PLUGINS environment variable
    monkeypatch.setattr(
        plugin_base, "OTHER_PLUGINS_PATHLIST", [str(environment_project)]
    )

    # pylint: disable-next=protected-access
    paths = plugin_base._get_plugin_search_paths()
    discover_plugins()

    assert paths == [
        osp.realpath(path)
        for path in (
            project,
            project / "src",
            other,
            missing,
            tmp_path / "default_plugins",
            environment_project,
            environment_project / "src",
        )
    ]
    assert {
        plugin_class.get_plugin_id()
        for plugin_class in PluginRegistry.get_plugin_classes()
    } == {"org.example.paths", "org.example.environment"}
