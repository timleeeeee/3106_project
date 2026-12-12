"""Set up a local Python environment and run Movie Night from any shell."""

from pathlib import Path
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parent
    env = project / ".venv"
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.is_file():
        print("Creating the project's Python environment ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)

    subprocess.run([str(python), "-m", "pip", "--disable-pip-version-check",
                    "install", "--quiet", "-r", str(project / "requirements.txt")], check=True)
    arguments = sys.argv[1:] or ["demo", "--users", "23", "698", "--interactive"]
    return subprocess.run([str(python), str(project / "movie_night.py"), *arguments]).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except OSError as error:
        sys.exit(f"Setup failed: {error}")
