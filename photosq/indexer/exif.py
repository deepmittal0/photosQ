from datetime import datetime, timezone
from PIL import Image, ExifTags

_TAGS = {value: key for key, value in ExifTags.TAGS.items()}

def _dms(value, ref):
    degrees, minutes, seconds = [float(part) for part in value]
    result = degrees + minutes / 60 + seconds / 3600
    return -result if ref in ("S", "W") else result

def read_exif(path: str) -> dict:
    with Image.open(path) as image:
        output = {"width": image.width, "height": image.height, "taken_at": None,
                  "camera": None, "gps_lat": None, "gps_lon": None}
        try:
            exif = image.getexif()
        except Exception:
            return output
        exif_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        timestamp = exif_ifd.get(_TAGS.get("DateTimeOriginal")) or exif.get(_TAGS.get("DateTime"))
        if timestamp:
            try:
                output["taken_at"] = datetime.strptime(str(timestamp), "%Y:%m:%d %H:%M:%S").replace(
                    tzinfo=timezone.utc).isoformat()
            except ValueError:
                pass
        make, model = exif.get(_TAGS.get("Make")), exif.get(_TAGS.get("Model"))
        output["camera"] = " ".join(str(value).strip() for value in (make, model) if value) or None
        try:
            gps = exif.get_ifd(0x8825)
            if gps and 2 in gps and 4 in gps:
                output["gps_lat"] = _dms(gps[2], gps.get(1, "N"))
                output["gps_lon"] = _dms(gps[4], gps.get(3, "E"))
        except Exception:
            pass
        return output
