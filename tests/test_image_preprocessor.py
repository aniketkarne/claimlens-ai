"""Tests for the image preprocessor's output-directory and resource handling."""

from pathlib import Path

import pytest
from PIL import Image

from app.services.image_preprocessor import ImagePreprocessor


@pytest.fixture
def sample_image(tmp_path) -> Path:
    """A small RGB image on disk."""
    path = tmp_path / "source.png"
    Image.new("RGB", (120, 80), color=(200, 40, 40)).save(path)
    return path


@pytest.fixture
def preprocessor(tmp_path, monkeypatch) -> ImagePreprocessor:
    """An ImagePreprocessor pointed at a not-yet-created upload dir."""
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    return ImagePreprocessor()


class TestUploadDirectoryCreation:
    """The preprocessor writes into upload_dir; it must create it first."""

    def test_ocr_creates_missing_upload_dir(self, preprocessor, sample_image):
        """preprocess_for_ocr must not raise FileNotFoundError on a fresh install."""
        assert not preprocessor.upload_dir.exists()

        out = preprocessor.preprocess_for_ocr(str(sample_image), "claim-1")

        assert Path(out).exists()
        assert Path(out).name == "claim-1_ocr_preprocessed.png"

    def test_vision_creates_missing_upload_dir(self, preprocessor, sample_image):
        """preprocess_for_vision must not raise FileNotFoundError on a fresh install."""
        assert not preprocessor.upload_dir.exists()

        out = preprocessor.preprocess_for_vision(str(sample_image), "claim-1")

        assert Path(out).exists()
        assert Path(out).name == "claim-1_vision_preprocessed.png"

    def test_existing_upload_dir_is_reused(self, preprocessor, sample_image):
        """A pre-existing directory is not an error."""
        preprocessor.upload_dir.mkdir(parents=True, exist_ok=True)

        out = preprocessor.preprocess_for_ocr(str(sample_image), "claim-1")
        assert Path(out).exists()

    def test_nested_upload_dir_is_created(self, tmp_path, monkeypatch, sample_image):
        """A multi-level upload path is created with parents."""
        from app.config import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "a" / "b" / "uploads"))
        pre = ImagePreprocessor()

        out = pre.preprocess_for_ocr(str(sample_image), "claim-1")
        assert Path(out).exists()


class TestPreprocessForOcr:
    """OCR preprocessing keeps its documented behaviour."""

    def test_output_is_readable_png(self, preprocessor, sample_image):
        """The written file is a valid PNG of the source size."""
        out = preprocessor.preprocess_for_ocr(str(sample_image), "claim-1")

        with Image.open(out) as img:
            assert img.format == "PNG"
            assert img.size == (120, 80)

    def test_target_size_is_applied(self, preprocessor, sample_image):
        """target_size resizes the output."""
        out = preprocessor.preprocess_for_ocr(
            str(sample_image), "claim-1", target_size=(60, 40)
        )

        with Image.open(out) as img:
            assert img.size == (60, 40)

    def test_unreadable_image_raises_value_error(self, preprocessor, tmp_path):
        """A non-image file raises the documented ValueError."""
        bad = tmp_path / "not-an-image.png"
        bad.write_text("this is not an image")

        with pytest.raises(ValueError, match="Failed to load image"):
            preprocessor.preprocess_for_ocr(str(bad), "claim-1")


class TestPreprocessForVision:
    """Vision preprocessing keeps its documented behaviour."""

    def test_large_image_is_downscaled_preserving_aspect(self, preprocessor, tmp_path):
        """An oversized image is scaled so the longest side equals max_size."""
        src = tmp_path / "big.png"
        Image.new("RGB", (2000, 1000), color=(10, 10, 200)).save(src)

        out = preprocessor.preprocess_for_vision(str(src), "claim-1", max_size=500)

        with Image.open(out) as img:
            assert img.size == (500, 250)

    def test_small_image_is_left_alone(self, preprocessor, sample_image):
        """An image already under max_size is not resized."""
        out = preprocessor.preprocess_for_vision(str(sample_image), "claim-1", max_size=1024)

        with Image.open(out) as img:
            assert img.size == (120, 80)


class TestGetImageInfo:
    """get_image_info reports metadata and releases the file handle."""

    def test_reports_size_mode_and_format(self, preprocessor, sample_image):
        """The documented keys are returned."""
        info = preprocessor.get_image_info(str(sample_image))

        assert info["path"] == str(sample_image)
        assert info["width"] == 120
        assert info["height"] == 80
        assert info["mode"] == "RGB"
        assert info["format"] == "PNG"

    def test_does_not_leak_the_file_handle(self, preprocessor, sample_image):
        """The source file stays deletable after the call returns."""
        preprocessor.get_image_info(str(sample_image))

        # On a leaked handle this raises PermissionError on Windows and keeps
        # the descriptor open on POSIX; the file must be removable either way.
        sample_image.unlink()
        assert not sample_image.exists()

    def test_missing_file_raises(self, preprocessor, tmp_path):
        """A missing path raises rather than returning empty metadata."""
        with pytest.raises(FileNotFoundError):
            preprocessor.get_image_info(str(tmp_path / "nope.png"))
