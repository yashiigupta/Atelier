"""
Tests for the request guards.

Before these existed the app ran with allow_origins=["*"] plus
allow_credentials=True, accepted uploads of unbounded size and arbitrary type
straight into memory with no decompression-bomb guard, and exposed two
unauthenticated POST endpoints that each trigger minutes of live scraping and
billable VLM calls.
"""

import asyncio
import io
import os
import unittest
from unittest import mock

from fastapi import HTTPException

from app.core import security


def _run(coro):
    return asyncio.run(coro)


class _FakeUpload:
    """Minimal UploadFile stand-in: chunked read + seek."""

    def __init__(self, data: bytes, content_type: str = "image/jpeg"):
        self._buf = io.BytesIO(data)
        self.content_type = content_type

    async def read(self, size: int = -1) -> bytes:
        return self._buf.read(size) if size and size > 0 else self._buf.read()

    async def seek(self, pos: int) -> None:
        self._buf.seek(pos)


def _jpeg(w: int = 64, h: int = 64) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


class TestCorsOrigins(unittest.TestCase):
    def test_defaults_to_localhost_never_wildcard(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FSA_CORS_ORIGINS", None)
            origins = security.cors_origins()
        self.assertNotIn("*", origins)
        self.assertTrue(all(o.startswith("http://") for o in origins))
        self.assertTrue(any("localhost" in o for o in origins))

    def test_env_override_is_parsed(self):
        with mock.patch.dict(os.environ, {"FSA_CORS_ORIGINS": "https://a.com, https://b.com"}):
            self.assertEqual(security.cors_origins(), ["https://a.com", "https://b.com"])

    def test_blank_env_falls_back_to_defaults(self):
        with mock.patch.dict(os.environ, {"FSA_CORS_ORIGINS": "  ,  "}):
            self.assertEqual(security.cors_origins(), list(security.DEFAULT_CORS_ORIGINS))


class TestUploadValidation(unittest.TestCase):
    def test_missing_upload_is_allowed(self):
        # Text-only search is a supported path.
        self.assertIsNone(_run(security.read_image_upload(None)))

    def test_valid_image_passes_through(self):
        data = _jpeg()
        got = _run(security.read_image_upload(_FakeUpload(data)))
        self.assertEqual(got, data)

    def test_oversized_upload_is_rejected_with_413(self):
        with mock.patch.dict(os.environ, {"FSA_MAX_UPLOAD_MB": "0.01"}):  # 10 KB
            big = _jpeg(2000, 2000)
            self.assertGreater(len(big), 10 * 1024)
            with self.assertRaises(HTTPException) as ctx:
                _run(security.read_image_upload(_FakeUpload(big)))
        self.assertEqual(ctx.exception.status_code, 413)

    def test_non_image_content_type_is_rejected_with_415(self):
        with self.assertRaises(HTTPException) as ctx:
            _run(security.read_image_upload(
                _FakeUpload(b"MZ\x90\x00", content_type="application/octet-stream")))
        self.assertEqual(ctx.exception.status_code, 415)

    def test_empty_upload_is_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            _run(security.read_image_upload(_FakeUpload(b"")))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_bytes_that_are_not_an_image_are_rejected_even_with_an_image_type(self):
        # Content-Type is client-supplied and trivially spoofed; the decode is not.
        with self.assertRaises(HTTPException) as ctx:
            _run(security.read_image_upload(
                _FakeUpload(b"definitely not an image" * 10, content_type="image/png")))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_decompression_bomb_is_rejected_on_declared_dimensions(self):
        # The point of checking .size from the lazy header read: a tiny file can
        # declare an enormous canvas, and the old code called Image.open().convert()
        # on raw upload bytes before any thumbnail, so the full decode happened first.
        with mock.patch.object(security, "MAX_IMAGE_PIXELS", 1000):
            with self.assertRaises(HTTPException) as ctx:
                _run(security.read_image_upload(_FakeUpload(_jpeg(200, 200))))  # 40k px
        self.assertEqual(ctx.exception.status_code, 413)


class _FakeClient:
    def __init__(self, host):
        self.host = host


class _FakeRequest:
    def __init__(self, host="127.0.0.1", token=None):
        self.client = _FakeClient(host) if host else None
        self.headers = {"X-Admin-Token": token} if token else {}


class TestAdminGate(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("FSA_ADMIN_TOKEN", None)

    def tearDown(self):
        self._env.stop()

    def test_loopback_is_allowed_when_no_token_is_configured(self):
        # Keeps the local UI button working without configuration.
        for host in ("127.0.0.1", "::1", "localhost"):
            security.require_admin(_FakeRequest(host))

    def test_remote_caller_is_rejected_when_no_token_is_configured(self):
        # The important half: an unconfigured deployment is not an open scraping
        # proxy. Defaulting to "allow" would have left exactly that.
        with self.assertRaises(HTTPException) as ctx:
            security.require_admin(_FakeRequest("203.0.113.7"))
        self.assertEqual(ctx.exception.status_code, 403)

    def test_unknown_client_is_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            security.require_admin(_FakeRequest(None))
        self.assertEqual(ctx.exception.status_code, 403)

    def test_configured_token_must_match(self):
        os.environ["FSA_ADMIN_TOKEN"] = "s3cret"
        security.require_admin(_FakeRequest("203.0.113.7", token="s3cret"))
        for bad in (None, "", "wrong", "s3cre"):
            with self.assertRaises(HTTPException) as ctx:
                security.require_admin(_FakeRequest("203.0.113.7", token=bad))
            self.assertEqual(ctx.exception.status_code, 401)

    def test_token_requirement_applies_to_loopback_too(self):
        # Once a token is set it is the only credential; loopback is not a bypass.
        os.environ["FSA_ADMIN_TOKEN"] = "s3cret"
        with self.assertRaises(HTTPException) as ctx:
            security.require_admin(_FakeRequest("127.0.0.1"))
        self.assertEqual(ctx.exception.status_code, 401)


class TestExpensiveEndpointsAreGated(unittest.TestCase):
    """Guards against the admin dependency being dropped in a future edit.

    Inspects the router objects rather than app.routes: this FastAPI version wraps
    included routers in an opaque _IncludedRouter that doesn't expose its children.
    """

    # (module, route path INCLUDING the router prefix) for every endpoint that
    # triggers minutes of live scraping and/or billable API calls.
    EXPENSIVE = (
        ("app.api.benchmark", "/benchmark/run"),
        ("app.api.index", "/index/refresh"),
    )
    CHEAP = (
        ("app.api.benchmark", "/benchmark/results"),
        ("app.api.index", "/index/status"),
    )

    @staticmethod
    def _dependency_fns(route):
        # FastAPI's Depends exposes `.dependency` (Dependant is what has `.call`).
        return [getattr(d, "dependency", None) for d in (route.dependencies or [])]

    def _route(self, module_name, path):
        import importlib
        router = importlib.import_module(module_name).router
        for r in router.routes:
            if getattr(r, "path", None) == path:
                return r
        self.fail(f"{module_name} has no route {path} "
                  f"(has: {[getattr(r, 'path', None) for r in router.routes]})")

    def test_each_expensive_endpoint_requires_admin(self):
        for module_name, path in self.EXPENSIVE:
            deps = self._dependency_fns(self._route(module_name, path))
            self.assertIn(
                security.require_admin, deps,
                f"{path} is not gated by require_admin — it would be an open "
                f"trigger for live scraping and paid API calls",
            )

    def test_cheap_read_endpoints_are_not_gated(self):
        # Status/results reads are safe and must stay usable without a token,
        # otherwise the UI can't render.
        for module_name, path in self.CHEAP:
            deps = self._dependency_fns(self._route(module_name, path))
            self.assertNotIn(security.require_admin, deps)


if __name__ == "__main__":
    unittest.main()
