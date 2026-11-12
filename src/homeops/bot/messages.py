"""The bot's chat texts (Spanish). Plain text, no Markdown, so nothing needs escaping."""

from homeops.db.models import Location
from homeops.tools.pantry import AddItemsResult, PantryItemView
from homeops.tools.stock import LowStockItem
from homeops.vision.draft import UNIT_LABEL, format_amount

LOCATION_LABEL = {
    Location.FRIDGE: "🧊 Nevera",
    Location.FREEZER: "❄️ Congelador",
    Location.PANTRY: "🥫 Despensa",
}

HELP = (
    "Esto es lo que sé hacer:\n"
    "📸 Mándame una foto de un ticket del súper y te digo qué he leído antes de "
    "guardarlo en la despensa.\n"
    "💬 Escríbeme normal: «me he comido 2 yogures», «he tirado la leche», "
    "«compré 1 kg de manzanas», «¿tengo huevos?», «¿qué caduca esta semana?»\n"
    "/despensa: lo que hay en casa\n"
    "/caduca: lo que caduca en los próximos 7 días (/caduca 3 para 3 días)\n"
    "/informe: los gastos del mes, con gráfico (/informe octubre para otro mes)\n"
    "/avisos: qué avisos mando y cuándo me callo (/silencio 23 7 para las horas de silencio)\n"
    "/ayuda: este mensaje"
)
WELCOME = "👋 ¡Hola! Soy HomeOps, llevo la despensa de casa.\n\n" + HELP
WELCOME_GROUP = (
    "👋 ¡Hola! Soy HomeOps, llevo la despensa de casa. Los avisos llegarán a este grupo. "
    "Aquí contesto cuando me mencionas (@) o respondes a un mensaje mío.\n\n" + HELP
)
DENIED = (
    "🔒 Este bot es privado. Si eres de la casa, pide que añadan tu ID de Telegram "
    "a TELEGRAM_ALLOWED_USERS: {user_id}"
)
READING = "📸 Leyendo el ticket… tardo unos 30 segundos."
UNREADABLE = "😕 No he podido leer el ticket. Prueba con otra foto: recta, entera y con buena luz."
NO_FOOD = "No he encontrado comida ni bebida en este ticket, así que no hay nada que guardar."
ASK = (
    "¿Lo añado a la despensa? Pulsa ✅ o responde «sí». "
    "Para corregir, escríbelo: «quita el 3», «el 2 son 2 kg», «añade pan»."
)
SAVING = "⏳ Guardando…"
CANCELLED = "❌ No lo he añadido."
SAVE_FAILED = "😕 No he podido guardarlo. Pulsa ✅ para intentarlo otra vez."
ALREADY_SAVED = (
    "🔁 Este ticket ya estaba guardado (mismo importe, tienda y día). No lo he añadido otra vez."
)
REPLACED = "↪️ Sustituido por el ticket nuevo."
UPDATED_BELOW = "✏️ Corregido: mira la versión nueva más abajo."
CLOSED_BY_TEXT = "✔️ Resuelto por mensaje."
NOT_PENDING = "Este ticket ya no está pendiente."
CART_NOT_PENDING = "Esta compra ya no está pendiente."
CART_SAVE_FAILED = "😕 No he podido guardar la compra. Pulsa ✅ para intentarlo otra vez."
AGENT_FAILED = "😕 Ahora mismo no puedo responder. ¿Está Ollama encendido? Prueba en un momento."
NO_REPLY = "Perdona, no te he entendido. ¿Puedes decirlo de otra forma?"
FAILED = "😕 Algo ha fallado. Prueba otra vez en un momento."
TOO_LONG = "✂️ Es muy largo para mí: escríbelo en menos de {limit} caracteres o en varios mensajes."
TOO_FAST = "⏳ Vas muy rápido. Espera un minuto y te sigo contestando."
TOO_BIG = "📎 La imagen pesa demasiado (más de 20 MB). Mándala como foto, no como archivo."

# Proactive messages (bot/jobs.py)
SUNDAY_PLAN = "☀️ ¡Buen domingo! Os propongo el menú de la semana:"
WEEKLY_DIGEST = "📊 Resumen de la semana"

# /avisos name -> (scheduled job in bot/jobs.py, label)
NOTICES = {
    "caducidad": ("expiry_alert", "Caducidad, cada día a las 09:00"),
    "plan": ("sunday_plan", "Menú y compra, el domingo a las 10:00"),
    "presupuesto": ("budget_digest", "Presupuesto, el domingo a las 20:00"),
    "reserva": ("low_stock_alert", "Lo de siempre que se acaba, cada día a las 18:00"),
}
NOTICES_HOW = (
    "Para apagar o encender uno: /avisos caducidad, plan, presupuesto o reserva.\n"
    "Horas de silencio: /silencio 23 7 (de 23:00 a 07:00) o /silencio no."
)
QUIET_HOW = "Dime las dos horas: /silencio 23 7 (de 23:00 a 07:00), o /silencio no para quitarlas."


LOW_STOCK = "🛒 Se está acabando lo de siempre:"


def format_low_stock(items: list[LowStockItem]) -> str:
    rows = []
    for i in items:
        every = "cada día" if i.every_days == 1 else f"cada ~{i.every_days} días"
        left = f"quedan {format_amount(i.left)} {UNIT_LABEL[i.unit]}" if i.left else "no queda"
        rows.append(f"• {i.name} (lo compráis {every}; {left})")
    return "\n".join([LOW_STOCK, *rows])


def format_notices(muted: list[str], quiet_from: int, quiet_until: int) -> str:
    rows = [f"{'❌' if job in muted else '✅'} {label}" for job, label in NOTICES.values()]
    quiet = (
        f"🌙 Silencio de {quiet_from:02d}:00 a {quiet_until:02d}:00: "
        "lo que toque entonces llega al acabar"
        if quiet_from != quiet_until
        else "🌙 Sin horas de silencio"
    )
    return "\n".join(["🔔 Avisos", *rows, quiet, "", NOTICES_HOW])


# Lines added to the agent's conversation so the model knows what the buttons did
RECEIPT_NOTE = "He leído un ticket de {store} con {count} productos; espero tu confirmación."
SAVED_NOTE = "He guardado el ticket en la despensa ({count} productos)."
ALREADY_SAVED_NOTE = "El ticket ya estaba guardado; no he añadido nada."
CANCELLED_NOTE = "Ticket cancelado; no he guardado nada."


def expiry_note(item: PantryItemView) -> str:
    """ "caduca en 3 días (aprox.)", or "" when there is no date."""
    days = item.days_left
    if days is None:
        return ""
    if days < 0:
        note = "caducó ayer" if days == -1 else f"caducó hace {-days} días"
    elif days == 0:
        note = "caduca hoy"
    elif days == 1:
        note = "caduca mañana"
    else:
        note = f"caduca en {days} días"
    return note + (" (aprox.)" if item.expiry_estimated else "")


def _row(item: PantryItemView, *, place: bool = False) -> str:
    parts = [f"{format_amount(item.quantity)} {UNIT_LABEL[item.unit]}"]
    if place:
        parts.append(LOCATION_LABEL[item.location])
    if note := expiry_note(item):
        parts.append(note)
    return f"• {item.name} — {' · '.join(parts)}"


def format_pantry(items: list[PantryItemView]) -> str:
    if not items:
        return "La despensa está vacía. Mándame la foto de un ticket para llenarla."
    sections = []
    for location, label in LOCATION_LABEL.items():
        rows = [_row(i) for i in items if i.location == location]
        if rows:
            sections.append("\n".join([label, *rows]))
    return "\n\n".join(sections)


def format_expiring(items: list[PantryItemView], days: int) -> str:
    if not items:
        return f"Nada caduca en los próximos {days} días. 👍"
    return "\n".join(
        [f"⏰ Caduca en los próximos {days} días:", *(_row(i, place=True) for i in items)]
    )


TELEGRAM_LIMIT = 4096  # per message, counted in UTF-16 units (an emoji is 2)


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """`text` in pieces Telegram accepts, cut at line breaks (rows are short)."""
    pieces, current = [], ""
    for line in text.split("\n"):
        candidate = f"{current}\n{line}" if current else line
        if current and len(candidate.encode("utf-16-le")) // 2 > limit:
            pieces.append(current)
            current = line
        else:
            current = candidate
    return [*pieces, current]


def format_added(result: AddItemsResult) -> str:
    return "\n".join(["✅ Añadido:", *(_row(i, place=True) for i in result.items)])
