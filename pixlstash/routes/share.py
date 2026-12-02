"""Public share endpoint - serves a picture by an embedded share token.

Route: GET /share/{token_slug}

The *token_slug* is the raw token value with the picture's file extension
appended (e.g. ``abc123xyz.jpg``).  This produces an embeddable, camera-roll-
friendly URL that looks like a normal image link.  No session cookie or
``?token=`` query parameter is required - the token IS the authentication.
"""

import logging
import os
from io import BytesIO

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from pixlstash.routes._helpers import CheckedFileResponse, picture_file_to_send
from pixlstash.routes.pictures import MEDIA_TYPE_BY_FORMAT
from pixlstash.routes.pictures._serving import BROWSER_ORIENTED_FORMATS
from pixlstash.services import share_service
from pixlstash.utils.image_processing.image_utils import ImageUtils
from pixlstash.utils.path_utils import checked_opener
from pixlstash.utils.watermark import apply_watermark

logger = logging.getLogger(__name__)


def create_router(server) -> APIRouter:
    """Return an APIRouter with the public picture share endpoint."""

    router = APIRouter()
    _not_found = HTMLResponse(content="404 Not Found", status_code=404)

    @router.get(
        "/share/{token_slug}",
        summary="Serve a shared picture",
        description=(
            "Serves the original picture file for a picture-scoped READ share token. "
            "The token value is embedded in the filename portion of the URL."
        ),
        include_in_schema=False,
        responses={200: {"content": {"image/*": {}}}},
    )
    def serve_shared_picture(request: Request, token_slug: str):
        # Split off the extension to recover the raw token value.
        name, dot_ext = os.path.splitext(token_slug)
        if not name or not dot_ext:
            return _not_found
        ext = dot_ext.lstrip(".").lower()

        matched_token = share_service.validate_picture_share_token(server.auth, name)
        if matched_token is None:
            return _not_found

        # The library pin, applied here by hand because the gate cannot see this
        # route's token (see share_token_is_for_active_library). 404, like every
        # other refusal here: a link to a non-active library must be
        # indistinguishable from one that never existed.
        if not share_service.share_token_is_for_active_library(
            server.auth, matched_token
        ):
            logger.info(
                "Refusing a share link minted for library %s while %s is active",
                getattr(matched_token, "library_uuid", None),
                server.auth.active_library_uuid(),
            )
            return _not_found

        pic_id = matched_token.resource_id
        pic = share_service.get_shared_picture(server.vault, pic_id)
        if not pic:
            return _not_found
        fmt_lower = (
            pic.format or os.path.splitext(pic.file_path)[1].lstrip(".")
        ).lower()

        if fmt_lower != ext:
            return _not_found

        sendable = picture_file_to_send(server, pic.file_path, pic.format)
        if sendable is None:
            return _not_found
        file_path, file_stat = sendable

        apply_wm = bool(getattr(matched_token, "watermark", False))
        # The browser turns only a JPEG it is sent as stored, as on the media
        # route (``routes/pictures/_serving.py``).
        orientation = int(getattr(pic, "orientation", None) or 1)
        reencoding = fmt_lower in ("heic", "heif") or apply_wm
        needs_transpose = orientation != 1 and (
            reencoding or fmt_lower not in BROWSER_ORIENTED_FORMATS
        )

        # Transcode HEIC/HEIF to JPEG - browsers cannot display these natively.
        # For watermarked or turned images, re-encode in the original format so
        # the URL extension and Content-Type remain consistent.
        if reencoding or needs_transpose:
            # A watermark can change without the file changing, so only a
            # plain conversion gets a validator.
            headers = {"Cache-Control": "no-cache, must-revalidate"}
            if not apply_wm:
                headers["ETag"] = (
                    f'W/"{file_stat.st_size}-{int(file_stat.st_mtime)}-{orientation}"'
                )
                if request.headers.get("if-none-match") == headers["ETag"]:
                    return Response(status_code=304, headers=headers)
            try:
                with (
                    open(file_path, "rb", opener=checked_opener(file_stat)) as source,
                    Image.open(source) as pil_img,
                ):
                    pil_img.load()
                    # Turned first, so the watermark lands the right way up.
                    if needs_transpose:
                        pil_img = ImageUtils.apply_exif_orientation(pil_img)
                    # A re-save drops a PNG's text chunks (ComfyUI's workflow
                    # and prompt), which the file sent as stored carried.
                    png_text = {
                        key: value
                        for key, value in pil_img.info.items()
                        if isinstance(value, str)
                    }
                    if apply_wm:
                        wm_bytes = share_service.get_user_watermark_bytes(
                            server.hub_engine, matched_token.user_id
                        )
                        if wm_bytes:
                            pil_img = apply_watermark(pil_img, wm_bytes)

                    # Determine output format: HEIC/HEIF → JPEG (browser compat);
                    # other formats → preserve original so content-type matches URL.
                    if fmt_lower in ("heic", "heif"):
                        out_fmt = "JPEG"
                        out_mime = "image/jpeg"
                        save_kwargs = {"quality": 92}
                        pil_img = pil_img.convert("RGB")
                    else:
                        out_fmt = pil_img.format or fmt_lower.upper()
                        if out_fmt.upper() in ("JPG", "JPEG"):
                            out_fmt = "JPEG"
                            pil_img = pil_img.convert("RGB")
                            save_kwargs = {"quality": 92}
                        else:
                            save_kwargs = {}
                            if out_fmt.upper() == "PNG" and png_text:
                                png_info = PngInfo()
                                for text_key, text_value in png_text.items():
                                    png_info.add_text(text_key, text_value)
                                save_kwargs["pnginfo"] = png_info
                        out_mime = MEDIA_TYPE_BY_FORMAT.get(
                            fmt_lower, "application/octet-stream"
                        )

                    buf = BytesIO()
                    pil_img.save(buf, format=out_fmt, **save_kwargs)
                    buf.seek(0)
                    return Response(
                        content=buf.read(),
                        media_type=out_mime,
                        headers=headers,
                    )
            except Exception as exc:
                logger.error(
                    "Failed to process shared picture id=%s: %s",
                    pic_id,
                    exc,
                )
                return HTMLResponse(
                    content="500 Internal Server Error", status_code=500
                )

        media_type = MEDIA_TYPE_BY_FORMAT.get(fmt_lower, "application/octet-stream")
        # Use no-cache so that token revocation takes effect on the next request.
        # The ETag lets that request be a 304 for an unchanged file, answered
        # here because FileResponse never answers If-None-Match.
        etag = f'W/"{file_stat.st_size}-{int(file_stat.st_mtime)}"'
        if request.headers.get("if-none-match") == etag:
            response = Response(status_code=304)
        else:
            response = CheckedFileResponse(
                file_path, stat_result=file_stat, media_type=media_type
            )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    return router
