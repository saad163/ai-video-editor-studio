"""
P0 Regression Tests — YouTube Auth, URL Normalization & Local Video Import
========================================================================
Covers:
  - URL normalization & tracking parameter removal (?si=...)
  - Unauthenticated default (no browser cookie extraction without consent)
  - User-authorized Chrome/Edge/Firefox & cookies.txt authentication
  - Accurate error classification (AuthRequired vs CookieAccess vs Unavailable vs Network)
  - Credential/cookie redaction
  - Cached video reuse
  - Local video file import bypassing yt-dlp
  - Template 3 UI controls for auth & local import
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from services.interview_scanner import (
    BrowserCookieAccessError,
    VideoDownloader,
    YouTubeAuthRequiredError,
    YouTubeNetworkError,
    YouTubeUnavailableError,
    get_url_cache_hash,
    is_valid_video_source,
    normalize_video_url,
)


def test_youtube_url_normalization_and_cache_hash_stability():
    """Tracking params (?si=...) and youtu.be/shorts formats normalize to same watch URL & hash."""
    u1 = "https://youtu.be/Wc5ABchJd-s?si=ih_1F7nXIsUz0AsX"
    u2 = "https://www.youtube.com/watch?v=Wc5ABchJd-s&feature=share"
    u3 = "https://www.youtube.com/shorts/Wc5ABchJd-s?si=xyz"

    assert normalize_video_url(u1) == "https://www.youtube.com/watch?v=Wc5ABchJd-s"
    assert normalize_video_url(u2) == "https://www.youtube.com/watch?v=Wc5ABchJd-s"
    assert normalize_video_url(u3) == "https://www.youtube.com/watch?v=Wc5ABchJd-s"
    assert get_url_cache_hash(u1) == get_url_cache_hash(u2) == get_url_cache_hash(u3)


def test_unauthenticated_default_never_extracts_browser_cookies(tmp_path):
    """Default auth_mode='none' must never pass cookiesfrombrowser or cookiefile to yt-dlp."""
    dl = VideoDownloader(download_dir=tmp_path)
    captured_opts = {}

    class FakeYDL:
        def __init__(self, opts):
            captured_opts.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            return {"id": "Wc5ABchJd-s", "ext": "mp4"}

        def prepare_filename(self, info):
            out = tmp_path / f"interview_{get_url_cache_hash('https://youtu.be/Wc5ABchJd-s')}.mp4"
            out.write_bytes(b"\x00" * 60_000)
            return str(out)

    with patch("yt_dlp.YoutubeDL", FakeYDL):
        res = dl.download("https://youtu.be/Wc5ABchJd-s?si=ih_1F7nXIsUz0AsX")

    assert res.exists()
    assert "cookiesfrombrowser" not in captured_opts
    assert "cookiefile" not in captured_opts
    assert captured_opts["retries"] == 2


def test_authorized_browser_and_cookies_file_options(tmp_path):
    """Explicit browser auth and cookies.txt pass expected yt-dlp options."""
    dl = VideoDownloader(download_dir=tmp_path)
    captured = {}

    class FakeYDL:
        def __init__(self, opts):
            captured.clear()
            captured.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            return {"id": "abc", "ext": "mp4"}

        def prepare_filename(self, info):
            out = tmp_path / f"interview_{get_url_cache_hash('https://youtu.be/abc')}.mp4"
            out.write_bytes(b"\x00" * 60_000)
            return str(out)

    with patch("yt_dlp.YoutubeDL", FakeYDL):
        dl.download("https://youtu.be/abc", force_redownload=True, auth_mode="chrome")
        assert captured.get("cookiesfrombrowser") == ("chrome",)

        ck_file = tmp_path / "cookies.txt"
        ck_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        dl.download("https://youtu.be/abc", force_redownload=True, auth_mode="cookies_file", cookies_file=str(ck_file))
        assert captured.get("cookiefile") == str(ck_file)


def test_error_classification_separates_auth_cookie_unavailable_and_network():
    """Auth bot-check must raise YouTubeAuthRequiredError, never YouTubeNetworkError."""
    e_auth = VideoDownloader._classify_yt_dlp_error(
        RuntimeError("ERROR: [youtube] Wc5ABchJd-s: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies"),
        "none",
    )
    assert isinstance(e_auth, YouTubeAuthRequiredError)
    assert "authentication" in str(e_auth).lower()

    e_cookie = VideoDownloader._classify_yt_dlp_error(
        RuntimeError("Could not copy Chrome cookie database"),
        "chrome",
    )
    assert isinstance(e_cookie, BrowserCookieAccessError)

    e_unavail = VideoDownloader._classify_yt_dlp_error(
        RuntimeError("ERROR: Video unavailable. This video is private."),
        "none",
    )
    assert isinstance(e_unavail, YouTubeUnavailableError)

    e_net = VideoDownloader._classify_yt_dlp_error(
        RuntimeError("ERROR: Unable to download webpage: timed out (getaddrinfo failed)"),
        "none",
    )
    assert isinstance(e_net, YouTubeNetworkError)

    # Ensure token/cookie redaction
    e_redact = VideoDownloader._classify_yt_dlp_error(
        RuntimeError("HTTP error cookie=SECRET_SESSION_12345 token=ABC_999"),
        "none",
    )
    assert "SECRET_SESSION_12345" not in str(e_redact)
    assert "ABC_999" not in str(e_redact)


def test_local_video_import_and_cached_video_reuse(tmp_path):
    """Local video files bypass yt-dlp; previously downloaded files are reused without network."""
    local_vid = tmp_path / "my_local_interview.mp4"
    local_vid.write_bytes(b"\x00" * 60_000)

    assert is_valid_video_source(str(local_vid)) is True
    dl = VideoDownloader(download_dir=tmp_path)

    with patch("yt_dlp.YoutubeDL") as mock_ydl:
        res = dl.download(str(local_vid))
        assert res == local_vid
        mock_ydl.assert_not_called()

        # Cached URL reuse
        url = "https://youtu.be/Wc5ABchJd-s?si=test123"
        cached = tmp_path / f"interview_{get_url_cache_hash(url)}.mp4"
        cached.write_bytes(b"\x00" * 60_000)
        res_cached = dl.download(url)
        assert res_cached == cached
        mock_ydl.assert_not_called()


def test_template3_ui_has_auth_and_local_import_controls(qapp):
    """Verify StudioView exposes YouTube Auth selector and Local Video import button."""
    from ui.views.studio_view import StudioView

    view = StudioView()
    assert hasattr(view, "btn_import_local_interview")
    assert hasattr(view, "combo_youtube_auth")
    assert view.combo_youtube_auth.currentData() == "none"
    assert hasattr(view, "btn_browse_cookies_txt")
    assert view.btn_browse_cookies_txt.isVisible() is False
    view.close()
