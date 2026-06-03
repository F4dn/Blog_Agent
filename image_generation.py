from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Literal

import httpx


SupportedImageSize = Literal["1024x1024", "1024x1536", "1536x1024"]

DEFAULT_PROVIDER = "azure_mai"
DEFAULT_MAI_DEPLOYMENT = "MAI-Image-2"
MAI_MAX_PIXELS = 1024 * 1024
DIMENSION_MULTIPLE = 16


class ImageGenerationError(RuntimeError):
    """Raised when an image provider cannot return usable image bytes."""


def normalize_image_path(filename: str, image_dir: Path | str = "images") -> Path:
    """Return a safe output path under image_dir, ignoring any incoming directory."""
    name = Path((filename or "").strip()).name
    if not name or name in {".", ".."}:
        name = "image.png"

    path = Path(name)
    suffix = path.suffix.lower() or ".png"
    stem = _safe_filename_stem(path.stem)
    return Path(image_dir) / f"{stem}{suffix}"


def resolve_image_dimensions(
    size: SupportedImageSize | str,
    *,
    max_pixels: int = MAI_MAX_PIXELS,
    multiple: int = DIMENSION_MULTIPLE,
) -> tuple[int, int]:
    """Parse requested dimensions and fit them within MAI's pixel limit."""
    try:
        width_text, height_text = size.lower().split("x", maxsplit=1)
        width = int(width_text)
        height = int(height_text)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ImageGenerationError(f"Unsupported image size: {size!r}.") from exc

    if width <= 0 or height <= 0:
        raise ImageGenerationError(f"Unsupported image size: {size!r}.")

    if width * height <= max_pixels:
        return width, height

    scale = (max_pixels / (width * height)) ** 0.5
    fitted_width = _round_down_to_multiple(width * scale, multiple)
    fitted_height = _round_down_to_multiple(height * scale, multiple)

    while fitted_width * fitted_height > max_pixels:
        if fitted_width >= fitted_height:
            fitted_width -= multiple
        else:
            fitted_height -= multiple

    return max(multiple, fitted_width), max(multiple, fitted_height)


def generate_image_bytes(
    prompt: str,
    *,
    size: SupportedImageSize | str = "1024x1024",
    provider: str | None = None,
) -> bytes:
    active_provider = (provider or os.getenv("IMAGE_PROVIDER") or DEFAULT_PROVIDER).lower()
    active_provider = active_provider.replace("-", "_")

    if active_provider in {"azure", "azure_mai", "mai"}:
        return _generate_azure_mai_image_bytes(prompt, size=size)

    raise ImageGenerationError(
        f"Unsupported IMAGE_PROVIDER {active_provider!r}. Supported provider: azure_mai."
    )


def _generate_azure_mai_image_bytes(
    prompt: str,
    *,
    size: SupportedImageSize | str,
) -> bytes:
    endpoint = os.getenv("MAI_IMAGE_ENDPOINT")
    api_key = os.getenv("MAI_IMAGE_API_KEY")
    missing = [
        name
        for name, value in {
            "MAI_IMAGE_ENDPOINT": endpoint,
            "MAI_IMAGE_API_KEY": api_key,
        }.items()
        if not value
    ]
    if missing:
        raise ImageGenerationError(f"Missing image config: {', '.join(missing)}.")

    deployment = (
        os.getenv("MAI_IMAGE_DEPLOYMENT_NAME")
        or os.getenv("MAI_IMAGE_MODEL")
        or DEFAULT_MAI_DEPLOYMENT
    )
    width, height = resolve_image_dimensions(size)
    url = f"{endpoint.rstrip('/')}/mai/v1/images/generations"

    try:
        response = httpx.post(
            url,
            headers={"api-key": api_key, "Content-Type": "application/json"},
            json={
                "model": deployment,
                "prompt": prompt,
                "width": width,
                "height": height,
            },
            timeout=120,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ImageGenerationError(_format_provider_http_error(exc.response)) from exc
    except httpx.TimeoutException as exc:
        raise ImageGenerationError("Azure MAI image generation timed out.") from exc
    except httpx.RequestError as exc:
        raise ImageGenerationError(
            f"Azure MAI image request failed: {_compact(str(exc), 220)}"
        ) from exc

    try:
        data = response.json()
        item = data["data"][0]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ImageGenerationError(
            "Azure MAI response did not match the expected image response shape."
        ) from exc

    b64 = item.get("b64_json")
    if b64:
        try:
            return base64.b64decode(b64)
        except ValueError as exc:
            raise ImageGenerationError("Azure MAI response contained invalid base64.") from exc

    img_url = item.get("url")
    if img_url:
        return _download_image_url(img_url)

    raise ImageGenerationError("Azure MAI response contained neither b64_json nor url.")


def _download_image_url(img_url: str) -> bytes:
    try:
        response = httpx.get(img_url, timeout=60)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ImageGenerationError(
            f"Azure MAI image download failed with {exc.response.status_code} "
            f"{exc.response.reason_phrase}."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ImageGenerationError("Azure MAI image download timed out.") from exc
    except httpx.RequestError as exc:
        raise ImageGenerationError(
            f"Azure MAI image download failed: {_compact(str(exc), 220)}"
        ) from exc

    return response.content


def _format_provider_http_error(response: httpx.Response) -> str:
    provider_message = _provider_message(response)
    status = response.status_code
    reason = response.reason_phrase

    if status == 400:
        advice = (
            "Check MAI_IMAGE_ENDPOINT, MAI_IMAGE_DEPLOYMENT_NAME, payload fields, "
            "and requested image size."
        )
    elif status == 429:
        advice = "Azure MAI quota or rate limit was exceeded."
        retry_after = response.headers.get("retry-after") or response.headers.get(
            "Retry-After"
        )
        if retry_after:
            advice = f"{advice} Retry after {retry_after}s."
    else:
        advice = "Provider returned an HTTP error."

    parts = [f"Azure MAI image generation failed with {status} {reason}.", advice]
    if provider_message:
        parts.append(f"Provider message: {provider_message}")

    return _compact(" ".join(parts), 700)


def _provider_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return _compact(response.text, 350)

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("code") or error.get("status")
            return _compact(str(message or error), 350)
        if error:
            return _compact(str(error), 350)
        return _compact(str(body), 350)

    return _compact(str(body), 350)


def _safe_filename_stem(stem: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", stem.strip())
    safe = re.sub(r"-{2,}", "-", safe).strip("-._")
    return safe or "image"


def _round_down_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(value) // multiple * multiple)


def _compact(value: str, limit: int) -> str:
    compacted = " ".join(value.split())
    if len(compacted) <= limit:
        return compacted
    return f"{compacted[: limit - 3].rstrip()}..."
