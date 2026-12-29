from fastapi import HTTPException, UploadFile
from PIL import Image

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000


def read_image(file: UploadFile):
    # UploadFile is already spooled. Check its size before decoding any pixels.
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Choose an image of 5 MiB or less")
    try:
        with Image.open(file.file) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Choose an image of 16 megapixels or less")
            return image.convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(413, "Choose an image of 16 megapixels or less")
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(400, "Could not read the image file")
