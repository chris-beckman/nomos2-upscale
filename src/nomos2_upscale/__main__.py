from nomos2_upscale.cli import app
from nomos2_upscale.messages import suppress_known_rocm_warnings

suppress_known_rocm_warnings()

if __name__ == "__main__":
    app()
