IMAGE ?= yubival:1.0.0

.PHONY: run test docker-test bench study local-run local-test

# One command: build the pinned image and run the full end-to-end demo (< 3 min)
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

test:
	docker build -t $(IMAGE) . && docker run --rm --entrypoint python $(IMAGE) -m pytest

bench:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) bench

study:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) study --seeds 1-10

# without Docker (uv + lockfile)
local-run:
	uv run --frozen python -m yubival demo
local-test:
	uv run --frozen pytest
