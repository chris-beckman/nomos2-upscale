from nomos2_upscaler.cli import app
from nomos2_upscaler.messages import suppress_known_rocm_warnings

suppress_known_rocm_warnings()

if __name__ == "__main__":
    app()
