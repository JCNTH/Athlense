"""Supabase storage + DB client helpers."""
import os
from supabase import create_client, Client

_client: Client | None = None


def get_supabase() -> Client:
    global _client
    if _client is None:
        url = os.environ["SUPABASE_URL"]
        key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
        _client = create_client(url, key)
    return _client


def upload_to_storage(bucket: str, path: str, data: bytes, content_type: str = "application/octet-stream"):
    sb = get_supabase()
    sb.storage.from_(bucket).upload(
        path, data,
        file_options={"content-type": content_type, "upsert": "true"}
    )


def download_from_storage(bucket: str, path: str) -> bytes:
    sb = get_supabase()
    return sb.storage.from_(bucket).download(path)


def get_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str:
    sb = get_supabase()
    result = sb.storage.from_(bucket).create_signed_url(path, expires_in)
    return result.get("signedUrl") or result.get("signedURL", "")


def get_signed_urls_batch(bucket: str, paths: list[str], expires_in: int = 3600) -> list[str]:
    """Generate signed URLs for multiple paths in a single call."""
    if not paths:
        return []
    sb = get_supabase()
    try:
        result = sb.storage.from_(bucket).create_signed_urls(paths, expires_in)
        return [r.get("signedURL", r.get("signedUrl", "")) for r in result]
    except Exception:
        # Fallback to individual calls if batch not supported
        return [get_signed_url(bucket, p, expires_in) for p in paths]


def delete_from_storage(bucket: str, paths: list[str]):
    sb = get_supabase()
    sb.storage.from_(bucket).remove(paths)
