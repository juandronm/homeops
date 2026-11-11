"""Generate synthetic Spanish supermarket receipts with exact answer keys.

    uv run python -m evals.synth_receipts [--count 30] [--seed 7]

Writes `evals/datasets/receipts/rNN.jpg` plus `labels.jsonl`. Three layouts
mimic how Mercadona, Lidl and Dia print lines (quantity first, "6 x 0,30"
under the name, quantity column). Half the receipts get phone-photo damage:
tilt, faded thermal print, uneven light, blur, noise and JPEG artefacts.

Store names are real because the parser must read them, but addresses and
tax ids are fake and every ticket says it is synthetic.
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "datasets" / "receipts"
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
FONTS = {
    "regular": ["consola.ttf", "DejaVuSansMono.ttf"],
    "bold": ["consolab.ttf", "DejaVuSansMono-Bold.ttf"],
}
WIDTH_CHARS = 42


# ------------------------------------------------------------------ catalogue


@dataclass(frozen=True, slots=True)
class Product:
    printed: str  # as the till prints it
    match: str  # regex the parsed name must match (accent-free, lowercase)
    price: float  # per pack, or per kg when weighed
    size: tuple[float, str] | None = None  # one pack: (1, "l"), (12, "unit")
    weighed: bool = False
    food: bool = True
    alt: tuple[tuple[float, str], ...] = ()  # other acceptable per-pack readings


CATALOGUE = [
    Product("LECHE ENT. 1L", r"leche", 0.89, (1, "l")),
    Product("LECHE SEMI. 1,5L", r"leche", 1.25, (1.5, "l")),
    Product("HUEVOS L 12U", r"huevo", 2.65, (12, "unit")),
    Product("YOGUR NATURAL 4X125G", r"yogur", 1.10, (4, "unit"), alt=((500, "g"),)),
    Product("PAN BARRA", r"\bpan\b|barra", 0.65),
    Product("ARROZ REDONDO 1KG", r"arroz", 1.35, (1, "kg")),
    Product("MACARRONES 500G", r"macarron", 0.95, (500, "g")),
    Product("ATUN CLARO PACK 3", r"atun", 3.20, (3, "unit")),
    Product("TOMATE FRITO 400G", r"tomate", 0.85, (400, "g")),
    Product("ACEITE OLIVA V.E. 1L", r"aceite", 8.95, (1, "l")),
    Product("PECH. POLLO FILETES", r"pollo|pechuga", 6.50, weighed=True),
    Product("TOMATE PERA", r"tomate", 2.19, weighed=True),
    Product("PLATANO CANARIO", r"platano", 2.29, weighed=True),
    Product("MANZANA GOLDEN", r"manzana", 1.99, weighed=True),
    Product("SALMON FRESCO", r"salmon", 14.90, weighed=True),
    Product("QUESO LONCHAS 250G", r"queso", 2.10, (250, "g")),
    Product("JAMON COCIDO 200G", r"jamon", 2.45, (200, "g")),
    Product("CERVEZA LATA 33CL", r"cerveza", 0.55, (330, "ml")),
    Product("AGUA MINERAL 1,5L", r"agua", 0.30, (1.5, "l")),
    Product("ZUMO NARANJA 1L", r"zumo", 1.30, (1, "l")),
    Product("LECHUGA ICEBERG", r"lechuga", 0.99),
    Product("CEBOLLA MALLA 1KG", r"cebolla", 1.49, (1, "kg")),
    Product("PATATA 3KG", r"patata", 3.29, (3, "kg")),
    Product("MANTEQUILLA 250G", r"mantequilla", 2.35, (250, "g")),
    Product("CAFE MOLIDO 250G", r"cafe", 2.99, (250, "g")),
    Product("GALLETAS MARIA 800G", r"galleta", 1.75, (800, "g")),
    Product("LENTEJAS 1KG", r"lenteja", 1.60, (1, "kg")),
    Product("DETERGENTE LIQ. 3L", r"detergente", 6.50, food=False),
    Product("PAPEL HIGIENICO 12R", r"papel", 4.25, food=False),
]
BAG = Product("BOLSA PLASTICO", r"bolsa", 0.15, food=False)


# ---------------------------------------------------------------- receipt data


@dataclass(slots=True)
class Line:
    printed: str
    match: str
    food: bool
    count: int  # packs bought (1 for weighed lines)
    weight_kg: float | None
    unit_price: float
    line_total: float
    accept: list[tuple[float, str]] = field(default_factory=list)  # pantry qty readings


@dataclass(slots=True)
class Receipt:
    id: str
    file: str
    layout: str
    photo: bool
    store: str
    when: str  # ISO datetime
    total: float
    lines: list[Line]


def _money(value: float) -> str:
    return f"{value:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def _kg(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def _line(product: Product, rng: random.Random) -> Line:
    if product.weighed:
        weight = round(rng.uniform(0.25, 1.6), 3)
        total = round(weight * product.price, 2)
        return Line(
            product.printed,
            product.match,
            product.food,
            1,
            weight,
            product.price,
            total,
            accept=[(weight, "kg")],
        )
    count = rng.choice([1, 1, 1, 2, 2, 3, 4, 6])
    total = round(count * product.price, 2)
    readings = [product.size or (1, "unit"), *product.alt]
    return Line(
        product.printed,
        product.match,
        product.food,
        count,
        None,
        product.price,
        total,
        accept=[(round(count * size, 3), unit) for size, unit in readings],
    )


def make_receipt(index: int, rng: random.Random, layout: str, photo: bool) -> Receipt:
    products = rng.sample(CATALOGUE, rng.randint(6, 13))
    lines = [_line(p, rng) for p in products]
    if rng.random() < 0.5:
        lines.append(_line(BAG, rng))
    when = datetime(2026, 10, 1, 9, 0) + timedelta(
        days=rng.randint(0, 27), minutes=rng.randint(0, 12 * 60)
    )
    store = {"mercadona": "Mercadona", "lidl": "Lidl", "dia": "Dia"}[layout]
    total = round(sum(line.line_total for line in lines), 2)
    rid = f"r{index:02d}"
    return Receipt(
        rid, f"{rid}.jpg", layout, photo, store, when.isoformat(timespec="minutes"), total, lines
    )


# ------------------------------------------------------------------ text layout


def _lr(left: str, right: str, width: int = WIDTH_CHARS) -> str:
    return f"{left[: width - len(right) - 1]:<{width - len(right)}}{right}"


def _center(text: str) -> str:
    return text.center(WIDTH_CHARS)


def _vat_block(total: float) -> list[str]:
    base4, base10 = round(total * 0.55 / 1.04, 2), round(total * 0.45 / 1.10, 2)
    return [
        "IVA     BASE IMPONIBLE (€)   CUOTA (€)",
        f"4%      {_money(base4):>12}       {_money(round(base4 * 0.04, 2)):>8}",
        f"10%     {_money(base10):>12}       {_money(round(base10 * 0.10, 2)):>8}",
    ]


def render_text(r: Receipt) -> list[tuple[str, bool]]:
    """Receipt as (text, bold) rows."""
    when = datetime.fromisoformat(r.when)
    rows: list[tuple[str, bool]] = []

    def add(text: str = "", bold: bool = False) -> None:
        rows.append((text, bold))

    rule = "-" * WIDTH_CHARS
    if r.layout == "mercadona":
        add(_center("MERCADONA, S.A."), True)
        add(_center("C/ FALSA 123, 46000 VALENCIA"))
        add(_center("TELEFONO: 960 000 000"))
        add(_center("NIF: A00000000"))
        add(f"{when:%d/%m/%Y %H:%M}  OP: {when.minute * 1731 % 999999:06d}")
        add(f"FACTURA SIMPLIFICADA: 2104-012-{when.day * 34567 % 999999:06d}")
        add(rule)
        add(_lr("Descripción", "P. Unit  Importe"))
        for ln in r.lines:
            if ln.weight_kg is not None:
                add(f"1 {ln.printed}")
                add(
                    _lr(
                        f"   {_kg(ln.weight_kg)} kg   {_money(ln.unit_price)} €/kg",
                        _money(ln.line_total),
                    )
                )
            elif ln.count > 1:
                add(
                    _lr(
                        f"{ln.count} {ln.printed}",
                        f"{_money(ln.unit_price):>6}  {_money(ln.line_total):>7}",
                    )
                )
            else:
                add(_lr(f"1 {ln.printed}", _money(ln.line_total)))
        add(rule)
        add(_lr("TOTAL (€)", _money(r.total)), True)
        add(_lr("TARJETA BANCARIA", _money(r.total)))
        add()
        rows.extend((row, False) for row in _vat_block(r.total))
    elif r.layout == "lidl":
        add(_center("LIDL"), True)
        add(_center("Lidl Supermercados S.A.U."))
        add(_center("C/ Ficticia 45, 28000 Madrid"))
        add(_center("NIF A00000000"))
        add(_lr("", "EUR"))
        for ln in r.lines:
            add(_lr(ln.printed.capitalize(), f"{_money(ln.line_total)} {'A' if ln.food else 'C'}"))
            if ln.weight_kg is not None:
                add(f"  {_kg(ln.weight_kg)} kg x {_money(ln.unit_price)} EUR/kg")
            elif ln.count > 1:
                add(f"  {ln.count} x {_money(ln.unit_price)}")
        add(rule)
        add(_lr("Total", _money(r.total)), True)
        add(_lr("Tarjeta", _money(r.total)))
        add()
        add(f"{when:%d.%m.%y}  {when:%H:%M}   0512 03 {when.minute * 77:04d}")
    else:  # dia
        add(_center("DIA RETAIL ESPAÑA S.A.U."), True)
        add(_center("AV. INVENTADA 7, 41000 SEVILLA"))
        add(_center("CIF: A00000000"))
        add(f"FECHA: {when:%d-%m-%Y}   HORA: {when:%H:%M}")
        add(rule)
        add(_lr("DESCRIPCION", "CANT   IMPORTE"))
        for ln in r.lines:
            qty = f"{_kg(ln.weight_kg)}kg" if ln.weight_kg is not None else str(ln.count)
            add(_lr(ln.printed, f"{qty:>8}  {_money(ln.line_total):>7}"))
        add(rule)
        add(_lr("TOTAL A PAGAR", _money(r.total)), True)
        add(_lr("EFECTIVO", _money(r.total)))
    add()
    add(_center("TICKET SINTETICO - SOLO PRUEBAS"))
    add(_center("GRACIAS POR SU VISITA"))
    return rows


# -------------------------------------------------------------------- drawing


def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for name in FONTS[kind]:
        for folder in FONT_DIRS:
            if (folder / name).exists():
                return ImageFont.truetype(str(folder / name), size)
    raise SystemExit(f"no monospace font found ({FONTS[kind]}); install Consolas or DejaVu")


def draw(rows: list[tuple[str, bool]]) -> Image.Image:
    size, step, margin = 20, 26, 22
    regular, bold = _font("regular", size), _font("bold", size)
    width = int(regular.getlength("M" * WIDTH_CHARS)) + 2 * margin
    img = Image.new("L", (width, len(rows) * step + 2 * margin + 30), 250)
    pen = ImageDraw.Draw(img)
    for i, (text, is_bold) in enumerate(rows):
        pen.text((margin, margin + i * step), text, fill=25, font=bold if is_bold else regular)
    return img


def as_photo(img: Image.Image, rng: random.Random) -> Image.Image:
    """Fade the thermal print, then fake a hand-held phone photo of it."""
    paper = ImageEnhance.Contrast(img).enhance(rng.uniform(0.55, 0.8)).convert("RGB")
    pad = 70
    table = tuple(rng.randint(60, 120) for _ in range(3))
    canvas = Image.new("RGB", (paper.width + 2 * pad, paper.height + 2 * pad), table)
    canvas.paste(paper, (pad, pad))
    canvas = canvas.rotate(rng.uniform(-4, 4), resample=Image.Resampling.BICUBIC, fillcolor=table)

    # Light falls off towards one corner
    light = Image.linear_gradient("L").resize(canvas.size).rotate(rng.choice([0, 90, 180, 270]))
    light = light.point(lambda v: 255 - int(v * rng.uniform(0.25, 0.4)))
    canvas = Image.composite(canvas, Image.new("RGB", canvas.size, (0, 0, 0)), light)

    noise = Image.effect_noise(canvas.size, rng.uniform(12, 22)).convert("RGB")
    canvas = Image.blend(canvas, noise, 0.08)
    canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.1)))
    scale = rng.uniform(0.85, 1.15)
    return canvas.resize((int(canvas.width * scale), int(canvas.height * scale)))


# ----------------------------------------------------------------------- main


def generate(count: int, seed: int, out_dir: Path = OUT_DIR) -> list[Receipt]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    layouts = ["mercadona", "lidl", "dia"]
    receipts = []
    for i in range(1, count + 1):
        receipt = make_receipt(i, rng, layouts[(i - 1) % 3], photo=i % 2 == 0)
        image = draw(render_text(receipt))
        if receipt.photo:
            as_photo(image, rng).save(out_dir / receipt.file, quality=72)
        else:
            image.save(out_dir / receipt.file, quality=88)
        receipts.append(receipt)
    with (out_dir / "labels.jsonl").open("w", encoding="utf-8") as f:
        for receipt in receipts:
            f.write(json.dumps(asdict(receipt), ensure_ascii=False) + "\n")
    return receipts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    receipts = generate(args.count, args.seed)
    lines = sum(len(r.lines) for r in receipts)
    print(f"Wrote {len(receipts)} receipts ({lines} lines) to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
