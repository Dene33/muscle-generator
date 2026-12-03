PY := .venv/bin/python -I -W ignore
CLI := $(PY) -m musclegen
SRC := src/musclegen
CORE := $(SRC)/xmltools.py $(SRC)/meshio.py $(SRC)/geometry.py $(SRC)/sides.py $(SRC)/leg.py
DATASET := $(CORE) $(SRC)/names.py $(SRC)/sources.py $(SRC)/dataset.py $(SRC)/gallery.py $(wildcard $(SRC)/readers/*.py)
M1 := $(CORE) $(SRC)/transfer.py $(SRC)/volume.py $(SRC)/meshing.py $(SRC)/sculpt.py $(SRC)/m1.py $(wildcard $(SRC)/export/*.py)
M3 := $(CORE) $(SRC)/sources.py $(SRC)/transfer.py $(SRC)/borrow.py $(SRC)/m3.py
M4 := $(CORE) $(SRC)/transfer.py $(SRC)/borrow.py $(SRC)/volume.py $(SRC)/meshing.py $(SRC)/sculpt.py $(SRC)/shapes.py $(SRC)/m4.py $(wildcard $(SRC)/export/*.py)
M4B := $(M4) $(SRC)/kernels.py $(SRC)/fibres.py $(SRC)/moments.py $(SRC)/m4b.py

MANIFEST := data/raw.manifest.json
EXTRACTED := data/extracted/.done
VOLUMES := data/volumes/.done
LEGS := data/legs/index.json
M1_OUT := results/m1/report.json
M3_OUT := results/m3/report.json
M4_OUT := results/m4/report.json
M4B_OUT := results/m4b/report.json
STROKE := results/stroke.json
RENDER := results/m1/gibbon_lines_sheet.png

.PHONY: all legs volumes m1 m3 m4 m4b stroke render verify test test-slow lint

all: legs volumes m1 m3 m4 m4b stroke
legs: $(LEGS)
volumes: $(VOLUMES)
m1: $(M1_OUT)
m3: $(M3_OUT)
m4: $(M4_OUT)
m4b: $(M4B_OUT)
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

$(M3_OUT): $(LEGS) params/m3.yaml $(M3)
	$(CLI) m3

$(M4_OUT): $(LEGS) $(VOLUMES) params/m4.yaml $(M4)
	$(CLI) m4

$(M4B_OUT): $(M4_OUT) params/m4b.yaml params/m4.yaml $(M4B)
	$(CLI) m4b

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
