import math
import re
from typing import Any

from app.rag.tools.base import BaseTool, ToolResult, clean_for_number_search

FORMAT_PRESETS = {
    "binary16": {"exp_bits": 5, "bias": 15, "frac_bits": 10, "name": "Media Precisión (16 bits)"},
    "media": {"exp_bits": 5, "bias": 15, "frac_bits": 10, "name": "Media Precisión (16 bits)"},
    "binary32": {
        "exp_bits": 8,
        "bias": 127,
        "frac_bits": 23,
        "name": "Precisión Simple (32 bits)",
    },
    "simple": {"exp_bits": 8, "bias": 127, "frac_bits": 23, "name": "Precisión Simple (32 bits)"},
    "binary64": {
        "exp_bits": 11,
        "bias": 1023,
        "frac_bits": 52,
        "name": "Doble Precisión (64 bits)",
    },
    "doble": {
        "exp_bits": 11,
        "bias": 1023,
        "frac_bits": 52,
        "name": "Doble Precisión (64 bits)",
    },
}


class IEEE754Tool(BaseTool):
    """Calculadora y desglosadora determinista para estándar IEEE 754 de coma flotante."""

    name = "ieee754"
    description = (
        "Calcula la representación en punto flotante IEEE 754 (media 16 bits, simple 32 bits, "
        "doble 64 bits o formato parametrizado). Devuelve signo, exponente sesgado, mantisa "
        "y palabra final en binario y hexadecimal con explicación paso a paso."
    )
    domain = "architecture"

    def run(
        self,
        value: float | int | str,
        format_name: str = "binary32",
        exp_bits: int | None = None,
        bias: int | None = None,
        frac_bits: int | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        fmt_key = format_name.lower().strip()
        if exp_bits is not None and frac_bits is not None:
            e_bits = exp_bits
            f_bits = frac_bits
            b_val = bias if bias is not None else ((1 << (e_bits - 1)) - 1)
            fmt_desc = f"Personalizado ({1 + e_bits + f_bits} bits)"
        elif fmt_key in FORMAT_PRESETS:
            preset = FORMAT_PRESETS[fmt_key]
            e_bits = preset["exp_bits"]
            b_val = preset["bias"]
            f_bits = preset["frac_bits"]
            fmt_desc = preset["name"]
        else:
            return ToolResult(
                success=False,
                output="",
                error=(
                    f"Formato '{format_name}' desconocido. Formatos disponibles: "
                    f"{', '.join(sorted(FORMAT_PRESETS.keys()))} o proveer exp_bits y frac_bits."
                ),
            )

        total_bits = 1 + e_bits + f_bits
        hex_len = (total_bits + 3) // 4

        try:
            val_float = float(value)
        except (ValueError, TypeError):
            return ToolResult(
                success=False,
                output="",
                error=f"Valor numérico no válido para IEEE 754: '{value}'",
            )

        # 1. Signo
        sign = 1 if math.copysign(1.0, val_float) < 0 else 0
        sign_bin = str(sign)

        # 2. Casos especiales: NaN
        if math.isnan(val_float):
            exp_bin = "1" * e_bits
            frac_bin = "1" + "0" * (f_bits - 1)  # Quiet NaN canónico
            full_bin = f"{sign_bin} {exp_bin} {frac_bin}"
            full_hex = hex(int(full_bin.replace(" ", ""), 2))[2:].upper().zfill(hex_len)
            return ToolResult(
                success=True,
                output=(
                    f"Formato: IEEE 754 {fmt_desc}\n"
                    f"Valor: NaN (Not a Number)\n"
                    f"- Signo: {sign_bin}\n"
                    f"- Exponente: {exp_bin} (todos 1)\n"
                    f"- Mantisa: {frac_bin} (distinta de cero)\n"
                    f"- Binario final: {full_bin}\n"
                    f"- Hexadecimal: 0x{full_hex}"
                ),
                data={
                    "format": fmt_desc,
                    "value": "NaN",
                    "sign": sign_bin,
                    "exponent_bin": exp_bin,
                    "fraction_bin": frac_bin,
                    "full_bin": full_bin,
                    "hex": f"0x{full_hex}",
                },
            )

        # 3. Casos especiales: Infinito (+Inf, -Inf)
        if math.isinf(val_float):
            exp_bin = "1" * e_bits
            frac_bin = "0" * f_bits
            full_bin = f"{sign_bin} {exp_bin} {frac_bin}"
            full_hex = hex(int(full_bin.replace(" ", ""), 2))[2:].upper().zfill(hex_len)
            inf_label = "-Infinito" if sign else "+Infinito"
            return ToolResult(
                success=True,
                output=(
                    f"Formato: IEEE 754 {fmt_desc}\n"
                    f"Valor: {inf_label}\n"
                    f"- Signo: {sign_bin}\n"
                    f"- Exponente: {exp_bin} (todos 1)\n"
                    f"- Mantisa: {frac_bin} (todos 0)\n"
                    f"- Binario final: {full_bin}\n"
                    f"- Hexadecimal: 0x{full_hex}"
                ),
                data={
                    "format": fmt_desc,
                    "value": inf_label,
                    "sign": sign_bin,
                    "exponent_bin": exp_bin,
                    "fraction_bin": frac_bin,
                    "full_bin": full_bin,
                    "hex": f"0x{full_hex}",
                },
            )

        # 4. Caso cero (+0.0, -0.0)
        if val_float == 0.0:
            exp_bin = "0" * e_bits
            frac_bin = "0" * f_bits
            full_bin = f"{sign_bin} {exp_bin} {frac_bin}"
            full_hex = hex(int(full_bin.replace(" ", ""), 2))[2:].upper().zfill(hex_len)
            return ToolResult(
                success=True,
                output=(
                    f"Formato: IEEE 754 {fmt_desc}\n"
                    f"Valor: {val_float}\n"
                    f"- Signo: {sign_bin}\n"
                    f"- Exponente: {exp_bin} (cero)\n"
                    f"- Mantisa: {frac_bin}\n"
                    f"- Binario final: {full_bin}\n"
                    f"- Hexadecimal: 0x{full_hex}"
                ),
                data={
                    "format": fmt_desc,
                    "value": val_float,
                    "sign": sign_bin,
                    "exponent_bin": exp_bin,
                    "exponent_dec": 0,
                    "bias": b_val,
                    "fraction_bin": frac_bin,
                    "full_bin": full_bin,
                    "hex": f"0x{full_hex}",
                },
            )

        abs_val = abs(val_float)

        # 5. Descomposición con math.frexp para evitar underflow artificial
        m, e = math.frexp(abs_val)
        true_exp = e - 1
        biased_exp = true_exp + b_val
        max_exp = (1 << e_bits) - 1

        if biased_exp >= max_exp:
            # Desbordamiento a infinito
            exp_bin = "1" * e_bits
            combined_frac = "0" * f_bits
            norm_str = "Infinito (overflow de exponente)"
        elif biased_exp <= 0:
            # Número subnormal
            biased_exp = 0
            exp_bin = "0" * e_bits
            # En subnormales: val = 0.F * 2^(1 - bias)
            curr = abs_val * (2.0 ** (b_val - 1))
            frac_bits_list = []
            for _ in range(f_bits):
                curr *= 2.0
                bit = int(curr)
                frac_bits_list.append(str(min(bit, 1)))
                curr -= bit
            combined_frac = "".join(frac_bits_list)
            norm_str = f"0.{combined_frac} * 2^{1 - b_val} (Subnormal)"
        else:
            # Número normalizado
            exp_bin = bin(biased_exp)[2:].zfill(e_bits)
            frac_part = 2.0 * m - 1.0  # mantisa fraccionaria sin el bit implícito 1
            frac_bits_list = []
            curr = frac_part
            for _ in range(f_bits):
                curr *= 2.0
                bit = int(curr)
                frac_bits_list.append(str(min(bit, 1)))
                curr -= bit
            combined_frac = "".join(frac_bits_list)
            norm_str = f"1.{combined_frac} * 2^{true_exp}"

        full_raw_bin = f"{sign_bin}{exp_bin}{combined_frac}"
        full_bin = f"{sign_bin} {exp_bin} {combined_frac}"
        full_hex = hex(int(full_raw_bin, 2))[2:].upper().zfill(hex_len)

        steps = [
            f"Paso 1: Signo = {sign_bin} ({'negativo' if sign else 'positivo'}).",
            f"Paso 2: Valor absoluto {abs_val} normalizado: {norm_str}.",
            f"Paso 3: Exponente no sesgado = {true_exp}. Con sesgo (bias={b_val}): "
            f"{true_exp} + {b_val} = {biased_exp} -> {exp_bin}_2 ({e_bits} bits).",
            f"Paso 4: Mantisa fraccionaria (sin bit implícito) -> {combined_frac} ({f_bits} bits).",
            f"Paso 5: Ensamblado final [S: {sign_bin}] [E: {exp_bin}] [M: {combined_frac}].",
        ]

        output = (
            f"Formato: IEEE 754 {fmt_desc}\n"
            f"Valor: {val_float}\n\n"
            + "\n".join(steps)
            + f"\n\nResultado Binario: {full_bin}\nResultado Hexadecimal: 0x{full_hex}"
        )

        return ToolResult(
            success=True,
            output=output,
            data={
                "format": fmt_desc,
                "value": val_float,
                "sign": sign_bin,
                "true_exponent": true_exp,
                "biased_exponent": biased_exp,
                "bias": b_val,
                "exponent_bin": exp_bin,
                "fraction_bin": combined_frac,
                "full_bin": full_bin,
                "hex": f"0x{full_hex}",
            },
        )

    def match_and_run(self, question: str) -> tuple[str, ToolResult] | None:
        low = question.lower()
        if not any(w in low for w in ("ieee", "flotante", "precisión", "precision")):
            return None

        fmt = "binary32"
        if any(w in low for w in ("media", "16", "binary16", "half")):
            fmt = "binary16"
        elif any(w in low for w in ("doble", "64", "binary64", "double")):
            fmt = "binary64"

        val: float | str | None = None
        if re.search(r"\bnan\b", low) or "not a number" in low:
            val = "nan"
        elif re.search(r"\binf\b", low) or any(w in low for w in ("infinito", "infinity")):
            val = "-inf" if any(neg in low for neg in ("-inf", "negativo", "menos")) else "inf"
        else:
            cleaned_q = clean_for_number_search(question)
            m_num = re.search(r"(-?\d+(?:\.\d+)?)", cleaned_q)
            if m_num:
                val = float(m_num.group(1))

        if val is None:
            return None
        res = self.run(value=val, format_name=fmt)
        return f"Cálculo IEEE 754 para {val} ({fmt}):", res
