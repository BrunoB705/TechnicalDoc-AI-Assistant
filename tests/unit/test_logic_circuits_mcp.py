import pytest

from app.mcp_servers.logic_circuits import (
    evaluate_and_draw_expression,
    evaluate_and_draw_netlist,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_expression_draws_png_and_computes_truth_table():
    summary, png = evaluate_and_draw_expression("Y = (A AND B) OR (NOT C)", title="Circuito 1")
    assert png.startswith(PNG_MAGIC)
    assert "Circuito 1" in summary
    assert "| A | B | C | Y |" in summary
    # A=0, B=0, C=0 -> Y=1; A=0, B=0, C=1 -> Y=0; A=1, B=1, C=1 -> Y=1
    assert "| 0 | 0 | 0 | 1 |" in summary
    assert "| 0 | 0 | 1 | 0 |" in summary
    assert "| 1 | 1 | 1 | 1 |" in summary


def test_netlist_mux2_draws_png_and_computes_truth_table():
    summary, png = evaluate_and_draw_netlist(
        inputs=["I0", "I1", "S"],
        gates=[{"id": "Y", "type": "MUX2", "inputs": ["I0", "I1"], "select": ["S"]}],
        outputs=["Y"],
        title="Mux 2:1",
    )
    assert png.startswith(PNG_MAGIC)
    assert "| I0 | I1 | S | Y |" in summary
    # Cuando S=0 -> Y=I0; cuando S=1 -> Y=I1
    assert "| 1 | 0 | 0 | 1 |" in summary
    assert "| 1 | 0 | 1 | 0 |" in summary
    assert "| 0 | 1 | 1 | 1 |" in summary


def test_netlist_shared_gates_and_mux4():
    summary, png = evaluate_and_draw_netlist(
        inputs=["A", "B", "S0", "S1"],
        gates=[
            {"id": "g_and", "type": "AND", "inputs": ["A", "B"]},
            {"id": "g_xor", "type": "XOR", "inputs": ["A", "B"]},
            {"id": "g_not", "type": "NOT", "inputs": ["A"]},
            {
                "id": "Y",
                "type": "MUX4",
                "inputs": ["g_and", "g_xor", "g_not", "B"],
                "select": ["S0", "S1"],
            },
        ],
        outputs=["Y"],
    )
    assert png.startswith(PNG_MAGIC)
    assert "| A | B | S0 | S1 | Y |" in summary


def test_invalid_expression_and_cycle_raise_value_error():
    with pytest.raises(ValueError):
        evaluate_and_draw_expression("Y = (A AND")

    with pytest.raises(ValueError):
        evaluate_and_draw_netlist(
            inputs=["A"],
            gates=[
                {"id": "g1", "type": "AND", "inputs": ["A", "g2"]},
                {"id": "g2", "type": "NOT", "inputs": ["g1"]},
            ],
            outputs=["g1"],
        )


def test_netlist_ffd_shift_register_and_comparator():
    summary, png = evaluate_and_draw_netlist(
        inputs=["b"],
        gates=[
            {"id": "FF0", "type": "FFD", "inputs": ["b"]},
            {"id": "FF1", "type": "FFD", "inputs": ["FF0"]},
            {"id": "Y", "type": "XNOR", "inputs": ["FF0", "FF1"]},
        ],
        outputs=["Y"],
        title="Comparador serial 2 bits",
    )
    assert png.startswith(PNG_MAGIC)
    assert "Flip-Flops tipo D" in summary
