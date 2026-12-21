"""channels.yaml: every channel a released model reads or writes is described, and the file is public."""

import re

import pytest

from bbdop import channels
from conftest import SHIPPED, golden_index, golden_model


def test_channels_yaml_loads():
    c = channels.public()
    assert c, "channels.yaml is empty"


@pytest.mark.golden
@pytest.mark.parametrize("name", sorted(SHIPPED.values()) if golden_index()["models"] else ["none"])
def test_every_channel_is_described(name):
    model = golden_model(name, "cpu")
    missing = []
    for p in model.schema.products:
        if not channels.has_product(p.name):
            missing.append(p.name)
            continue
        missing += [f"{p.name}/{v}" for v in p.values if channels.rule(p.name, v, "array") is None]
        missing += [f"{p.name}/{m} (meta)" for m in p.meta if channels.rule(p.name, m, "meta") is None]
    assert not missing, missing


@pytest.mark.golden
@pytest.mark.parametrize("name", sorted(SHIPPED.values()) if golden_index()["models"] else ["none"])
def test_model_names_are_public(name):
    model = golden_model(name, "cpu")
    names = " ".join([model.name, *model.schema.names, *model.schema.value_channels, *model.schema.meta_channels])
    assert not re.search(r"prepbufr|_v[0-9]\b|_raw\b|nonwp", names), names
