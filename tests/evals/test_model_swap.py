import struct
import zlib

from evals.benchmarks.model_swap import tiny_png


def test_tiny_png_is_a_valid_png() -> None:
    png = tiny_png(size=16)

    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (16, 16)
    # IDAT holds 16 rows of 1 filter byte + 16 grey pixels
    idat_len = struct.unpack(">I", png[33:37])[0]
    assert png[37:41] == b"IDAT"
    assert len(zlib.decompress(png[41 : 41 + idat_len])) == 16 * 17
