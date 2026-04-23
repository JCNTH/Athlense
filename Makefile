.PHONY: install frontend backend dev build gpu

CONDA_ACTIVATE = source $$(conda info --base)/etc/profile.d/conda.sh && conda activate sam_3d_body

install:
	$(CONDA_ACTIVATE) && cd backend && pip install -r requirements.txt
	cd athlense-app && npm install

frontend:
	cd athlense-app && npx next build && npx next start -p 3000

frontend-dev:
	cd athlense-app && npx next dev -p 3000

backend:
	$(CONDA_ACTIVATE) && cd backend && python run.py

gpu:
	sshpass -p 'cmumbl' ssh -o StrictHostKeyChecking=no cmumbl@172.24.56.10 'bash /home/cmumbl/Code/athlense-inference/start.sh'

dev:
	@echo "Run in three terminals:"
	@echo "  make backend    # FastAPI on :8000 (sam_3d_body conda env)"
	@echo "  make frontend   # Next.js on :3000"
	@echo "  make gpu        # GPU inference server on CMU :8001"

build:
	cd athlense-app && npx next build
