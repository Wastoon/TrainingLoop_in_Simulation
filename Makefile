PYTHON ?= /usr/bin/python3
PYTHONPATH := src

.PHONY: test phase0-verify phase1-verify phase2-verify phase3-verify phase4-verify phase5-verify verify-all run-nl-demo mcp-stdio mcp-http check-scripts sync-remote setup-remote-check

run-nl-demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_nl_task.py --task "Locate and inspect the occluded ceramic mug" --s2-backend scripted --sim-backend mock

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

phase0-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase0/verify_phase0_alignment.py

phase1-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase1/verify_phase1_core.py

phase2-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase2/verify_phase2_perception.py

phase3-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase3/verify_phase3_mcp_and_runtime.py

phase4-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase4/verify_phase4_flywheel.py

phase5-verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase5/verify_phase5_release.py

verify-all:
	PYTHON=$(PYTHON) bash scripts/run_all_verifications.sh

mcp-stdio:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase3/run_mcp_server.py --transport stdio

mcp-http:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/phase3/run_mcp_server.py --transport streamable-http

check-scripts:
	bash -n scripts/remote/sync_to_devbox.sh scripts/remote/setup_remote_env.sh scripts/remote/run_phase0_remote_checks.sh

sync-remote:
	bash scripts/remote/sync_to_devbox.sh

setup-remote-check:
	bash scripts/remote/setup_remote_env.sh --check-only
