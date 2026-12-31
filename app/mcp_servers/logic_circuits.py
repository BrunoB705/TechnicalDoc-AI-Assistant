import base64
import itertools
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import schemdraw  # noqa: E402
import schemdraw.elements as elm  # noqa: E402
import schemdraw.logic as logic  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ImageContent, TextContent  # noqa: E402
from schemdraw.parsing import logicparse  # noqa: E402

_BINARY_OPS = {"AND", "NAND", "OR", "NOR", "XOR", "XNOR"}
_OP_ALIASES = {
    "&": "AND",
    "&&": "AND",
    "*": "AND",
    "|": "OR",
    "||": "OR",
    "+": "OR",
    "!": "NOT",
    "~": "NOT",
    "^": "XOR",
}
_TOKEN_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|&&|\|\||[()&*|!~+^])\s*")
_PRECEDENCE = {
    "OR": 1,
    "NOR": 1,
    "XOR": 2,
    "XNOR": 2,
    "AND": 3,
    "NAND": 3,
}


@dataclass
class _ASTNode:
    op: str  # "VAR", "NOT", or binary op
    value: str = ""
    children: tuple["_ASTNode", ...] = ()


def _tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            snippet = expr[pos : pos + 12]
            raise ValueError(f"Carácter inesperado en expresión booleana cerca de: {snippet!r}")
        raw = m.group(1)
        upper = raw.upper()
        if raw in _OP_ALIASES:
            tokens.append(_OP_ALIASES[raw])
        elif upper in _BINARY_OPS or upper == "NOT":
            tokens.append(upper)
        else:
            tokens.append(raw)
        pos = m.end()
    return tokens


class _BoolParser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> _ASTNode:
        if not self.tokens:
            raise ValueError("La expresión booleana está vacía.")
        node = self._parse_binary(1)
        if self.pos != len(self.tokens):
            raise ValueError(f"Token inesperado al final de la expresión: {self.peek()!r}")
        return node

    def _parse_binary(self, min_prec: int) -> _ASTNode:
        left = self._parse_unary()
        while (tok := self.peek()) in _PRECEDENCE and _PRECEDENCE[tok] >= min_prec:
            op = self.consume()
            right = self._parse_binary(_PRECEDENCE[op] + 1)
            left = _ASTNode(op=op, children=(left, right))
        return left

    def _parse_unary(self) -> _ASTNode:
        tok = self.peek()
        if tok == "NOT":
            self.consume()
            return _ASTNode(op="NOT", children=(self._parse_unary(),))
        if tok == "(":
            self.consume()
            inner = self._parse_binary(1)
            if self.peek() != ")":
                raise ValueError("Falta paréntesis de cierre ')' en la expresión.")
            self.consume()
            return inner
        if tok is None or tok in _BINARY_OPS or tok == ")":
            raise ValueError(f"Se esperaba un operando y se encontró: {tok!r}")
        return _ASTNode(op="VAR", value=self.consume())


def _collect_vars(node: _ASTNode, seen: list[str]) -> None:
    if node.op == "VAR":
        if node.value not in seen:
            seen.append(node.value)
    else:
        for ch in node.children:
            _collect_vars(ch, seen)


def _eval_ast(node: _ASTNode, env: dict[str, int]) -> int:
    if node.op == "VAR":
        return env[node.value]
    if node.op == "NOT":
        return 1 - _eval_ast(node.children[0], env)
    a = _eval_ast(node.children[0], env)
    b = _eval_ast(node.children[1], env)
    if node.op == "AND":
        return a & b
    if node.op == "NAND":
        return 1 - (a & b)
    if node.op == "OR":
        return a | b
    if node.op == "NOR":
        return 1 - (a | b)
    if node.op == "XOR":
        return a ^ b
    if node.op == "XNOR":
        return 1 - (a ^ b)
    raise ValueError(f"Operador no soportado: {node.op}")


def _ast_to_logicparse(node: _ASTNode) -> str:
    if node.op == "VAR":
        return node.value
    if node.op == "NOT":
        return f"(not {_ast_to_logicparse(node.children[0])})"
    left = _ast_to_logicparse(node.children[0])
    right = _ast_to_logicparse(node.children[1])
    return f"({left} {node.op.lower()} {right})"


def _format_truth_table(
    input_names: list[str],
    output_names: list[str],
    eval_fn: Any,
) -> str:
    if not input_names:
        return ""
    if len(input_names) > 5:
        return (
            f"_Tabla de verdad omitida ({len(input_names)} entradas; "
            f"el máximo para tabla completa es 5)._"
        )
    header = "| " + " | ".join(input_names + output_names) + " |"
    sep = "| " + " | ".join("---" for _ in input_names + output_names) + " |"
    rows = [header, sep]
    for combo in itertools.product((0, 1), repeat=len(input_names)):
        env = dict(zip(input_names, combo, strict=True))
        outs = eval_fn(env)
        vals = [str(v) for v in combo] + [str(outs[o]) for o in output_names]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def evaluate_and_draw_expression(expression: str, title: str = "") -> tuple[str, bytes]:
    """Parsea una expresión booleana, calcula su tabla de verdad y la renderiza en PNG."""
    raw = (expression or "").strip()
    if "=" in raw:
        lhs, rhs = raw.split("=", 1)
        out_name = lhs.strip() or "Y"
        expr_body = rhs.strip()
    else:
        out_name = "Y"
        expr_body = raw

    tokens = _tokenize(expr_body)
    ast = _BoolParser(tokens).parse()

    variables: list[str] = []
    _collect_vars(ast, variables)

    logic_str = _ast_to_logicparse(ast)
    d = logicparse(logic_str, outlabel=out_name)
    png_bytes = d.get_imagedata("png")

    table_md = _format_truth_table(
        variables,
        [out_name],
        lambda env: {out_name: _eval_ast(ast, env)},
    )
    heading = title.strip() or f"Circuito lógico: {out_name} = {expr_body}"
    summary = f"**{heading}**\n\nExpresión: `{out_name} = {expr_body}`\n\n{table_md}".strip()
    return summary, png_bytes


def _eval_gate(gate_type: str, in_vals: list[int], sel_vals: list[int]) -> int:
    g = gate_type.upper()
    if g == "NOT":
        return 1 - in_vals[0]
    if g == "BUF":
        return in_vals[0]
    if g == "AND":
        return int(all(in_vals))
    if g == "NAND":
        return int(not all(in_vals))
    if g == "OR":
        return int(any(in_vals))
    if g == "NOR":
        return int(not any(in_vals))
    if g == "XOR":
        res = 0
        for v in in_vals:
            res ^= v
        return res
    if g == "XNOR":
        res = 0
        for v in in_vals:
            res ^= v
        return 1 - res
    if g == "MUX2":
        return in_vals[1] if sel_vals[0] else in_vals[0]
    if g == "MUX4":
        # select = [S1, S0] (MSB primero) o [S]
        idx = (sel_vals[0] << 1) | sel_vals[1]
        return in_vals[idx]
    raise ValueError(f"Tipo de compuerta no soportado: {gate_type}")


def _make_gate_element(gate: dict[str, Any]) -> elm.Element:
    gtype = str(gate["type"]).upper()
    gid = str(gate["id"])
    n_in = len(gate.get("inputs", []))
    if gtype == "NOT":
        return logic.Not().label(gid, "top")
    if gtype == "BUF":
        return logic.Buf().label(gid, "top")
    if gtype == "AND":
        return logic.And(inputs=max(2, n_in)).label(gid, "top")
    if gtype == "NAND":
        return logic.Nand(inputs=max(2, n_in)).label(gid, "top")
    if gtype == "OR":
        return logic.Or(inputs=max(2, n_in)).label(gid, "top")
    if gtype == "NOR":
        return logic.Nor(inputs=max(2, n_in)).label(gid, "top")
    if gtype == "XOR":
        return logic.Xor(inputs=max(2, n_in)).label(gid, "top")
    if gtype == "XNOR":
        return logic.Xnor(inputs=max(2, n_in)).label(gid, "top")
    if gtype in {"MUX2", "MUX4"}:
        n_data = 2 if gtype == "MUX2" else 4
        n_sel = 1 if gtype == "MUX2" else 2
        pins = (
            [elm.IcPin(name=f"I{i}", side="left", pin=f"I{i}") for i in range(n_data)]
            + [elm.IcPin(name=f"S{i}", side="bottom", pin=f"S{i}") for i in range(n_sel)]
            + [elm.IcPin(name="Y", side="right", pin="Y")]
        )
        return elm.Ic(pins=pins, w=2.4, h=max(2.6, 0.8 * n_data)).label(f"{gtype}\n({gid})", "top")
    if gtype == "FFD":
        pins = [
            elm.IcPin(name="D", side="left", pin="D"),
            elm.IcPin(name=">", side="left", pin="CLK"),
            elm.IcPin(name="Q", side="right", pin="Q"),
        ]
        return elm.Ic(pins=pins, w=2.0, h=2.2).label(f"FF-D\n({gid})", "top")
    raise ValueError(f"Tipo de compuerta no soportado: {gtype}")


def evaluate_and_draw_netlist(
    inputs: list[str],
    gates: list[dict[str, Any]],
    outputs: list[str],
    title: str = "",
) -> tuple[str, bytes]:
    """Valida, simula y dibuja un netlist de compuertas lógicas y multiplexores."""
    if not inputs:
        raise ValueError("El netlist debe tener al menos una entrada.")
    if not gates:
        raise ValueError("El netlist debe tener al menos una compuerta.")
    if not outputs:
        raise ValueError("El netlist debe declarar al menos una salida.")

    input_set = set(inputs)
    gate_map: dict[str, dict[str, Any]] = {}
    for g in gates:
        gid = str(g.get("id", "")).strip()
        gtype = str(g.get("type", "")).strip().upper()
        if not gid:
            raise ValueError("Cada compuerta debe tener un 'id' no vacío.")
        if gid in gate_map or gid in input_set:
            raise ValueError(f"Identificador duplicado en netlist: '{gid}'.")
        if gtype not in {
            "AND",
            "OR",
            "NOT",
            "NAND",
            "NOR",
            "XOR",
            "XNOR",
            "BUF",
            "MUX2",
            "MUX4",
            "FFD",
        }:
            raise ValueError(f"Compuerta no soportada: '{gtype}'.")
        g_inputs = list(g.get("inputs", []))
        g_select = list(g.get("select", []))
        if gtype in {"NOT", "BUF", "FFD"} and len(g_inputs) != 1:
            raise ValueError(f"La compuerta '{gid}' ({gtype}) requiere exactamente 1 entrada.")
        if gtype in {"AND", "OR", "NAND", "NOR", "XOR", "XNOR"} and len(g_inputs) < 2:
            raise ValueError(f"La compuerta '{gid}' ({gtype}) requiere al menos 2 entradas.")
        if gtype == "MUX2" and (len(g_inputs) != 2 or len(g_select) != 1):
            raise ValueError(f"'{gid}' (MUX2) requiere 2 entradas de datos y 1 de selección.")
        if gtype == "MUX4" and (len(g_inputs) != 4 or len(g_select) != 2):
            raise ValueError(f"'{gid}' (MUX4) requiere 4 entradas de datos y 2 de selección.")
        gate_map[gid] = {
            "id": gid,
            "type": gtype,
            "inputs": g_inputs,
            "select": g_select,
        }

    # Validación de referencias y orden topológico (Kahn)
    in_degree: dict[str, int] = {gid: 0 for gid in gate_map}
    dependents: dict[str, list[str]] = {gid: [] for gid in gate_map}
    level: dict[str, int] = {name: 0 for name in inputs}

    for gid, g in gate_map.items():
        refs = g["inputs"] + g["select"]
        for ref in refs:
            if ref in input_set:
                continue
            if ref not in gate_map:
                raise ValueError(f"Referencia desconocida '{ref}' en compuerta '{gid}'.")
            in_degree[gid] += 1
            dependents[ref].append(gid)

    queue: deque[str] = deque(gid for gid, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []
    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        refs = gate_map[cur]["inputs"] + gate_map[cur]["select"]
        level[cur] = 1 + max((level[r] for r in refs), default=0)
        for dep in dependents[cur]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != len(gate_map):
        raise ValueError(
            "Se detectó un ciclo en el netlist; solo se admiten circuitos combinacionales."
        )

    for out in outputs:
        if out not in input_set and out not in gate_map:
            raise ValueError(f"La salida '{out}' no corresponde a ninguna entrada ni compuerta.")

    def _simulate(env: dict[str, int]) -> dict[str, int]:
        state = dict(env)
        for gid in topo_order:
            g = gate_map[gid]
            in_vals = [state[r] for r in g["inputs"]]
            sel_vals = [state[r] for r in g["select"]]
            state[gid] = _eval_gate(g["type"], in_vals, sel_vals)
        return {o: state[o] for o in outputs}

    # Dibujo por niveles en schemdraw
    by_level: dict[int, list[str]] = {}
    for gid in topo_order:
        by_level.setdefault(level[gid], []).append(gid)

    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=10, unit=2.2)
        node_anchors: dict[str, Any] = {}

        # Entradas a la izquierda
        y_step = 2.2
        for idx, name in enumerate(inputs):
            y = -idx * y_step
            dot = d.add(elm.Dot().at((0, y)).label(name, "left"))
            node_anchors[name] = dot.center

        # Compuertas por nivel
        placed_gates: dict[str, elm.Element] = {}
        x_step = 5.2
        for lvl in sorted(by_level):
            gids = by_level[lvl]
            for idx, gid in enumerate(gids):
                g = gate_map[gid]
                x = lvl * x_step
                y = -idx * 3.4
                elem = d.add(_make_gate_element(g).at((x, y)))
                placed_gates[gid] = elem
                if g["type"] in {"MUX2", "MUX4"}:
                    node_anchors[gid] = elem.Y
                elif g["type"] == "FFD":
                    node_anchors[gid] = elem.Q
                else:
                    node_anchors[gid] = elem.out

        # Conexiones
        for gid in topo_order:
            g = gate_map[gid]
            elem = placed_gates[gid]
            if g["type"] in {"MUX2", "MUX4"}:
                for i, ref in enumerate(g["inputs"]):
                    pin = getattr(elem, f"I{i}")
                    d.add(elm.Wire("|-", k=0.4).at(node_anchors[ref]).to(pin))
                for i, ref in enumerate(g["select"]):
                    pin = getattr(elem, f"S{i}")
                    d.add(elm.Wire("|-", k=0.4).at(node_anchors[ref]).to(pin))
            elif g["type"] == "FFD":
                ref = g["inputs"][0]
                d.add(elm.Wire("|-", k=0.4).at(node_anchors[ref]).to(elem.D))
            elif g["type"] in {"NOT", "BUF"}:
                ref = g["inputs"][0]
                d.add(elm.Wire("|-", k=0.4).at(node_anchors[ref]).to(elem.in1))
            else:
                for i, ref in enumerate(g["inputs"], start=1):
                    pin = getattr(elem, f"in{i}")
                    d.add(elm.Wire("|-", k=0.4).at(node_anchors[ref]).to(pin))

        # Salidas a la derecha
        for out in outputs:
            d.add(elm.Line().right(1.0).at(node_anchors[out]).label(out, "right"))

    png_bytes = d.get_imagedata("png")
    has_seq = any(g["type"] == "FFD" for g in gate_map.values())
    if has_seq:
        table_md = (
            "_Circuito secuencial con Flip-Flops tipo D ($Q_{n+1} = D_n$ por flanco de reloj)._"
        )
    else:
        table_md = _format_truth_table(inputs, outputs, _simulate)
    heading = title.strip() or f"Circuito lógico ({', '.join(outputs)})"
    summary = f"**{heading}**\n\n{table_md}".strip()
    return summary, png_bytes


mcp = MCPServer("logic-circuits")


@mcp.tool()
def build_circuit_from_expression(
    expression: str, title: str = ""
) -> list[TextContent | ImageContent]:
    """Genera un diagrama de circuito lógico y su tabla de verdad desde una expresión booleana.

    Ejemplos: 'Y = (A AND B) OR (NOT C)', 'F = (A XOR B) AND C'.
    Operadores soportados: AND, OR, NOT, NAND, NOR, XOR, XNOR.
    """
    summary, png = evaluate_and_draw_expression(expression, title=title)
    b64 = base64.b64encode(png).decode("ascii")
    return [
        TextContent(type="text", text=summary),
        ImageContent(type="image", data=b64, mime_type="image/png"),
    ]


@mcp.tool()
def build_circuit_from_netlist(
    inputs: list[str],
    gates: list[dict[str, Any]],
    outputs: list[str],
    title: str = "",
) -> list[TextContent | ImageContent]:
    """Genera un circuito lógico con compuertas, multiplexores (MUX2, MUX4) o Flip-Flops (FFD).

    - inputs: lista de nombres de señales de entrada (ej. ['I0', 'I1', 'S'] o ['b']).
    - gates: lista de dicts {id, type, inputs, select?}. Tipos: AND, OR, NOT, NAND, NOR, XOR,
      XNOR, BUF, FFD (Flip-Flop tipo D, 1 entrada D), MUX2 (2 inputs + 1 select),
      MUX4 (4 inputs + 2 select [MSB, LSB]).
    - outputs: lista de IDs de compuertas o señales de salida.
    """
    summary, png = evaluate_and_draw_netlist(inputs, gates, outputs, title=title)
    b64 = base64.b64encode(png).decode("ascii")
    return [
        TextContent(type="text", text=summary),
        ImageContent(type="image", data=b64, mime_type="image/png"),
    ]


if __name__ == "__main__":
    mcp.run()
