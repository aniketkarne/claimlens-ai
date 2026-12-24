"""Tests for the file utilities."""

import os

from app.utils.file_utils import (
    generate_unique_filename,
    get_file_extension,
    is_valid_image_file,
    is_valid_pdf_file,
)


class TestGenerateUniqueFilename:
    """Uniqueness must be judged against the directory the file lands in."""

    def test_unique_against_target_directory(self, tmp_path):
        """A name already present in the target dir must not be reused."""
        (tmp_path / "claim.jpg").write_bytes(b"x")
        (tmp_path / "claim_1.jpg").write_bytes(b"x")

        name = generate_unique_filename("claim", "jpg", directory=str(tmp_path))

        assert name == "claim_2.jpg"
        assert not (tmp_path / name).exists()

    def test_first_name_when_target_dir_is_empty(self, tmp_path):
        """An empty target dir yields the plain name."""
        assert generate_unique_filename("claim", "jpg", directory=str(tmp_path)) == "claim.jpg"

    def test_counter_skips_every_existing_name(self, tmp_path):
        """The counter walks past a contiguous run of taken names."""
        for name in ("claim.jpg", "claim_1.jpg", "claim_2.jpg", "claim_3.jpg"):
            (tmp_path / name).write_bytes(b"x")

        assert generate_unique_filename("claim", "jpg", directory=str(tmp_path)) == "claim_4.jpg"

    def test_target_dir_collision_is_invisible_to_cwd(self, tmp_path, monkeypatch):
        """Regression: the old code checked the CWD, so a target-dir clash passed."""
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        target = tmp_path / "uploads"
        target.mkdir()
        (target / "claim.jpg").write_bytes(b"x")

        monkeypatch.chdir(elsewhere)

        name = generate_unique_filename("claim", "jpg", directory=str(target))
        assert name == "claim_1.jpg"

    def test_defaults_to_cwd(self, tmp_path, monkeypatch):
        """Omitting the directory keeps the previous CWD-relative behaviour."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "claim.jpg").write_bytes(b"x")

        assert generate_unique_filename("claim", "jpg") == "claim_1.jpg"

    def test_missing_directory_returns_plain_name(self, tmp_path):
        """A directory that does not exist yet cannot hold a collision."""
        missing = tmp_path / "not-created-yet"
        assert generate_unique_filename("claim", "jpg", directory=str(missing)) == "claim.jpg"

    def test_accepts_path_object(self, tmp_path):
        """A Path is accepted as well as a string."""
        (tmp_path / "claim.jpg").write_bytes(b"x")
        assert generate_unique_filename("claim", "jpg", directory=tmp_path) == "claim_1.jpg"


class TestExtensionHelpers:
    """Extension helpers keep their existing contract."""

    def test_get_file_extension_lowercases(self):
        assert get_file_extension("Claim.JPG") == "jpg"
        assert get_file_extension("archive.tar.gz") == "gz"
        assert get_file_extension("noext") == ""

    def test_image_extensions(self):
        for name in ("a.png", "a.JPG", "a.jpeg", "a.tiff", "a.tif", "a.bmp", "a.gif"):
            assert is_valid_image_file(name) is True
        assert is_valid_image_file("a.pdf") is False

    def test_pdf_extension(self):
        assert is_valid_pdf_file("a.PDF") is True
        assert is_valid_pdf_file("a.png") is False
