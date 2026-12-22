#!/usr/bin/env python3
"""
Auditor de Repositorio (Integridad SHA-256, Secretos y Licencias) - AGs-Core v3
Uso local: python3 repo_auditor.py [directorio]
"""
import hashlib
import re
import sys
from pathlib import Path

SECRET_PATTERNS = [
    (r"api_key\s*[:=].*['\"]([A-Za-z0-9_\-]{12,})['\"]", "Posible API Key hardcodeada"),
    (r"password[a-z_]*\s*[:=].*['\"]([^'\"]{6,})['\"]", "Posible password hardcodeado"),
    (r"sk-[A-Za-z0-9]{20,}", "Posible clave OpenAI/similar"),
    (r"ghp_[A-Za-z0-9]{20,}", "Posible token GitHub"),
    (r"AIza[0-9A-Za-z\-_]{35}", "Posible clave Google API"),
]

COPYLEFT_MARKERS = [
    "All Rights " + "Reserved",
    "GNU General Public " + "License",
    "Proprietary and " + "Confidential",
]


def audit_directory(root_dir: str):
    root = Path(root_dir)
    py_files = sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )
    print(f"=== AUDITORÍA DE INTEGRIDAD Y SEGURIDAD ({len(py_files)} archivos .py) ===")
    findings = []
    for p in py_files:
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8", errors="replace")
        print(f"SHA256 | {p.name:36s} | {len(data):7d} B | {sha}")
        if p.name == "repo_auditor.py":
            continue
        for pat, desc in SECRET_PATTERNS:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                val = m.group(0)
                if "TOKEN_DE_APLICACION_CONFIGURABLE" in val or "os.getenv" in val:
                    continue
                findings.append((p.name, "SECRETO", desc, val[:60]))
        for marker in COPYLEFT_MARKERS:
            if marker.lower() in text.lower():
                findings.append((p.name, "LICENCIA", f"Marcador encontrado: {marker}", marker))

    print("\n=== HALLAZGOS ===")
    if not findings:
        print("OK: 0 secretos hardcodeados y 0 marcadores de copyright/licencia restrictiva de terceros.")
        return 0
    for f in findings:
        print(f"ALERTA | {f[0]} | {f[1]} | {f[2]} | {f[3]}")
    return 1


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    sys.exit(audit_directory(target))
