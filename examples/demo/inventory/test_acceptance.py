"""Independent acceptance tests for the inventory spec. The agents never see these."""
import json

import pytest

from inventory.models import Inventory, Item
from inventory import storage
from inventory.cli import main


def make():
    inv = Inventory()
    inv.add(Item("B2", "bolt", 5, 0.25))
    inv.add(Item("A1", "anchor", 50, 1.5))
    inv.add(Item("C3", "clamp", 2, 4.0))
    return inv


# models -------------------------------------------------------------------

def test_items_sorted_by_sku():
    assert [i.sku for i in make().items()] == ["A1", "B2", "C3"]


def test_duplicate_sku_rejected():
    inv = make()
    with pytest.raises(ValueError):
        inv.add(Item("A1", "again", 1, 1.0))


@pytest.mark.parametrize("qty,price", [(-1, 1.0), (1, -0.5)])
def test_negative_values_rejected(qty, price):
    with pytest.raises(ValueError):
        Inventory().add(Item("X", "x", qty, price))


def test_remove_lowers_stock_and_keeps_empty_items():
    inv = make()
    inv.remove("C3", 2)
    assert inv.get("C3").quantity == 0
    assert "C3" in [i.sku for i in inv.items()]


def test_remove_errors():
    inv = make()
    with pytest.raises(KeyError):
        inv.remove("NOPE", 1)
    with pytest.raises(ValueError):
        inv.remove("B2", 6)
    assert inv.get("B2").quantity == 5, "a failed remove must not change stock"


def test_get_unknown():
    with pytest.raises(KeyError):
        make().get("NOPE")


def test_low_stock_is_strict_and_sorted():
    assert [i.sku for i in make().low_stock(5)] == ["C3"]
    assert [i.sku for i in make().low_stock(6)] == ["B2", "C3"]


def test_total_value():
    assert make().total_value() == pytest.approx(5 * 0.25 + 50 * 1.5 + 2 * 4.0)


# storage ------------------------------------------------------------------

def test_round_trip(tmp_path):
    path = tmp_path / "db.json"
    storage.save(make(), path)
    json.loads(path.read_text())  # really JSON
    back = storage.load(path)
    assert [(i.sku, i.name, i.quantity, i.price) for i in back.items()] == [
        (i.sku, i.name, i.quantity, i.price) for i in make().items()]


def test_missing_file_is_empty(tmp_path):
    assert storage.load(tmp_path / "none.json").items() == []


def test_invalid_json_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(ValueError):
        storage.load(path)


def test_missing_field_rejected(tmp_path):
    path = tmp_path / "db.json"
    storage.save(make(), path)
    data = json.loads(path.read_text())
    # Drop "price" from every item, wherever the agent put them.
    def strip(node):
        if isinstance(node, dict):
            node.pop("price", None)
            for v in node.values():
                strip(v)
        elif isinstance(node, list):
            for v in node:
                strip(v)
    strip(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        storage.load(path)


# cli ----------------------------------------------------------------------

def run(tmp_path, *args):
    return main(["--db", str(tmp_path / "inv.json"), *args])


def test_cli_add_list_persists(tmp_path, capsys):
    assert run(tmp_path, "add", "B2", "bolt", "5", "0.25") == 0
    assert run(tmp_path, "add", "A1", "anchor", "50", "1.5") == 0
    capsys.readouterr()
    assert run(tmp_path, "list") == 0
    lines = [l.split() for l in capsys.readouterr().out.strip().splitlines()]
    assert [l[0] for l in lines] == ["A1", "B2"]
    assert lines[1][1] == "bolt" and int(lines[1][2]) == 5 and float(lines[1][3]) == 0.25


def test_cli_remove_and_report(tmp_path, capsys):
    run(tmp_path, "add", "A1", "anchor", "50", "1.5")
    run(tmp_path, "add", "C3", "clamp", "2", "4.0")
    assert run(tmp_path, "remove", "A1", "45") == 0
    capsys.readouterr()
    assert run(tmp_path, "report", "--low", "10") == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out[:-1] == ["A1", "C3"]
    assert out[-1] == "total value: 15.50"


def test_cli_errors_return_1(tmp_path, capsys):
    assert run(tmp_path, "remove", "NOPE", "1") == 1
    assert capsys.readouterr().err.strip() != ""
    run(tmp_path, "add", "A1", "anchor", "1", "1.0")
    capsys.readouterr()
    assert run(tmp_path, "add", "A1", "again", "1", "1.0") == 1
    assert capsys.readouterr().err.strip() != ""
