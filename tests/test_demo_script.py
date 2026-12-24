"""Contract tests for the browser demo script.

The script drives a live browser, so these tests exercise the parts that do
not need one: the module imports without Playwright installed, resolves its
test image from the repository, and compiles a GIF with the documented frame
timing.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "demo_gif.py"


def load_demo_module():
    """Import scripts/demo_gif.py without executing it."""
    spec = importlib.util.spec_from_file_location("claimlens_demo_gif", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["claimlens_demo_gif"] = module
    spec.loader.exec_module(module)
    return module


class TestModuleImport:
    """Importing the script must not need Playwright or a browser."""

    def test_imports_without_playwright_installed(self):
        """Playwright is an optional extra; the module still imports."""
        module = load_demo_module()
        assert hasattr(module, "capture_screenshots")
        assert hasattr(module, "build_gif")
        assert hasattr(module, "main")

    def test_playwright_import_is_deferred(self):
        """The playwright import lives inside the function, not at module scope."""
        tree = ast.parse(SCRIPT.read_text())

        module_level = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                module_level.extend(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                module_level.append(node.module.split(".")[0])

        assert "playwright" not in module_level

    def test_no_import_time_side_effects(self, tmp_path, monkeypatch):
        """Importing must not create directories or delete files."""
        monkeypatch.setenv("DEMO_SCREENSHOT_DIR", str(tmp_path / "shots"))
        assert not (tmp_path / "shots").exists()

        module = load_demo_module()

        assert not (tmp_path / "shots").exists()
        assert module.SCREENSHOT_DIR == tmp_path / "shots"


class TestTestImageResolution:
    """The script must point at the sample image the repository ships."""

    def test_test_image_exists(self):
        """TEST_IMAGE resolves to a real file in the checkout."""
        module = load_demo_module()
        assert Path(module.TEST_IMAGE).exists()

    def test_test_image_is_the_repo_sample(self):
        """It is sample_data/test_claim.jpg, not a /tmp path."""
        module = load_demo_module()
        assert Path(module.TEST_IMAGE).name == "test_claim.jpg"
        assert Path(module.TEST_IMAGE).parent.name == "sample_data"

    def test_test_image_is_absolute(self):
        """An absolute path means the script works from any CWD."""
        module = load_demo_module()
        assert Path(module.TEST_IMAGE).is_absolute()


class TestBuildGif:
    """GIF compilation uses Pillow and the documented frame timing."""

    def _make_screenshots(self, tmp_path, count=3):
        paths = []
        for i in range(count):
            p = tmp_path / f"step_{i}.png"
            Image.new("RGB", (1200, 900), color=(i * 40, 60, 120)).save(p)
            paths.append(str(p))
        return paths

    def test_writes_animated_gif(self, tmp_path):
        """The output is an animated GIF with one frame per screenshot."""
        module = load_demo_module()
        shots = self._make_screenshots(tmp_path, 3)
        out = str(tmp_path / "demo.gif")

        module.build_gif(shots, out)

        with Image.open(out) as img:
            assert img.format == "GIF"
            assert img.is_animated
            assert img.n_frames == 3

    def test_frame_duration_matches_documented_seconds(self, tmp_path):
        """FRAME_SECONDS is seconds; the encoded delay must match it."""
        module = load_demo_module()
        shots = self._make_screenshots(tmp_path, 2)
        out = str(tmp_path / "demo.gif")

        module.build_gif(shots, out)

        expected_ms = int(module.FRAME_SECONDS * 1000)
        with Image.open(out) as img:
            assert img.info["duration"] == expected_ms

    def test_gif_loops_forever(self, tmp_path):
        """loop=0 means loop indefinitely."""
        module = load_demo_module()
        shots = self._make_screenshots(tmp_path, 2)
        out = str(tmp_path / "demo.gif")

        module.build_gif(shots, out)

        with Image.open(out) as img:
            assert img.info["loop"] == 0

    def test_frames_are_resized_to_gif_width(self, tmp_path):
        """Screenshots are scaled to GIF_WIDTH preserving aspect ratio."""
        module = load_demo_module()
        shots = self._make_screenshots(tmp_path, 2)
        out = str(tmp_path / "demo.gif")

        module.build_gif(shots, out)

        with Image.open(out) as img:
            assert img.size[0] == module.GIF_WIDTH
            assert img.size[1] == int(900 * module.GIF_WIDTH / 1200)

    def test_empty_screenshot_list_raises(self, tmp_path):
        """Nothing to compile is an error, not an empty file."""
        module = load_demo_module()

        with pytest.raises(ValueError, match="No screenshots"):
            module.build_gif([], str(tmp_path / "demo.gif"))

    def test_source_screenshots_are_not_modified(self, tmp_path):
        """build_gif reads the screenshots and leaves them on disk."""
        module = load_demo_module()
        shots = self._make_screenshots(tmp_path, 2)
        out = str(tmp_path / "demo.gif")

        module.build_gif(shots, out)

        for path in shots:
            assert Path(path).exists()

    def test_uses_pillow_not_imageio(self):
        """imageio is not a dependency; Pillow writes the GIF."""
        source = SCRIPT.read_text()
        assert "imageio" not in source
        assert "from PIL import Image" in source


class TestDesktopCopy:
    """The Desktop copy is opt-in, not unconditional."""

    def test_no_unconditional_desktop_copy(self):
        """Importing or running must not write to ~/Desktop by default."""
        source = SCRIPT.read_text()
        assert 'Path.home() / "Desktop"' not in source

    def test_copy_to_is_a_cli_flag(self):
        """The copy destination is supplied by the caller."""
        source = SCRIPT.read_text()
        assert "--copy-to" in source
        assert "args.copy_to" in source
