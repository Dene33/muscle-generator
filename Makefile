PY := .venv/bin/python -I -W ignore
CLI := $(PY) -m musclegen
SRC := src/musclegen
CORE := $(SRC)/xmltools.py $(SRC)/meshio.py $(SRC)/geometry.py $(SRC)/sides.py $(SRC)/leg.py
DATASET := $(CORE) $(SRC)/names.py $(SRC)/sources.py $(SRC)/dataset.py $(SRC)/gallery.py $(wildcard $(SRC)/readers/*.py)
M1 := $(CORE) $(SRC)/transfer.py $(SRC)/volume.py $(SRC)/meshing.py $(SRC)/m1.py $(wildcard $(SRC)/export/*.py)

MANIFEST := data/raw.manifest.json
EXTRACTED := data/extracted/.done
VOLUMES := data/volumes/.done
LEGS := data/legs/index.json
M1_OUT := results/m1/report.json
STROKE := results/stroke.json
RENDER := results/m1/gibbon_lines_sheet.png

.PHONY: all legs volumes m1 stroke render verify test test-slow lint

all: legs volumes m1 stroke
legs: $(LEGS)
volumes: $(VOLUMES)
m1: $(M1_OUT)
stroke: $(STROKE)
render: $(RENDER)

verify:
	$(CLI) data verify

$(EXTRACTED): $(MANIFEST) $(SRC)/archive.py $(SRC)/prepare.py
	$(CLI) data verify
	$(CLI) data extract
	touch $@

$(VOLUMES): $(EXTRACTED) $(SRC)/prepare.py scripts/blender/fbx_to_obj.py
	$(CLI) volumes
	touch $@

$(LEGS): $(EXTRACTED) params/build.yaml $(DATASET)
	$(CLI) build

$(M1_OUT): $(LEGS) params/m1.yaml $(M1)
	$(CLI) m1

$(STROKE): $(MANIFEST) params/stroke.yaml $(SRC)/stroke.py $(SRC)/geometry.py
	$(CLI) stroke

$(RENDER): $(M1_OUT) scripts/blender/render.py
	$(CLI) render

test:
	$(PY) -m pytest -q

test-slow:
	$(PY) -m pytest -q -m slow

lint:
	.venv/bin/ruff format --check src tests scripts && .venv/bin/ruff check src tests scripts
