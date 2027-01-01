"""Small deterministic tools. Model output never becomes executable code."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, localcontext

def run(action):
    kind = action["action"]
    if kind == "date":
        start = action.get("start", "today")
        day = (datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
               if start == "today" else date.fromisoformat(start))
        days = int(str(action.get("days", 0)))
        if abs(days) > 36500:
            raise ValueError("Date offset too large")
        result = day + timedelta(days=days)
        return f"{day} + ({days}) days = {result} ({result:%A})"
    if kind != "calculate":
        raise ValueError("Unknown tool")
    a, b = (Decimal(str(action[key])) for key in ("a", "b"))
    if any(not n.is_finite() or abs(n.adjusted()) > 30 or
           len(n.as_tuple().digits) > 25 for n in (a, b)):
        raise ValueError("Unsupported number")
    with localcontext() as ctx:
        ctx.prec = 50
        op = action["op"]
        answer = {"+": lambda: a+b, "-": lambda: a-b, "*": lambda: a*b,
                  "/": lambda: a/b, "%": lambda: a*b/100}[op]()
        return f"{a} {op} {b} = {answer}" if op != "%" else f"{a}% of {b} = {answer}"
