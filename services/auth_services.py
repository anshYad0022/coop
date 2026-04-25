"""services/auth_services.py — authentication helpers for CUPRUM."""
from __future__ import annotations
import hashlib
import hmac
import os
from typing import Optional, Dict, Any

# Employees are defined in config so this module can validate without
# importing app state.
from config import EMPLOYEES


def verify_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Validate username/password against EMPLOYEES registry.
    Returns the employee dict on success, None on failure.
    Uses constant-time comparison to prevent timing attacks.
    """
    username = username.strip().lower()
    emp = EMPLOYEES.get(username)
    if emp is None:
        # Still do a dummy compare to avoid timing oracle
        hmac.compare_digest("dummy", "dummy")
        return None
    if hmac.compare_digest(emp["password"], password):
        return emp
    return None


def make_session_payload(username: str, emp: Dict[str, Any]) -> Dict[str, Any]:
    """Build the dict that gets stored in the Flask session."""
    return {
        "user": username,
        "name": emp["name"],
        "role": emp["role"],
    }


def password_strength(password: str) -> str:
    """
    Very simple password strength hint — not used for enforcement.
    Returns 'weak' | 'medium' | 'strong'.
    """
    score = 0
    if len(password) >= 8:
        score += 1
    if any(c.isdigit() for c in password):
        score += 1
    if any(c in "!@#$%^&*()-_=+[]{}|;:,.<>?" for c in password):
        score += 1
    if any(c.isupper() for c in password) and any(c.islower() for c in password):
        score += 1
    return ["weak", "weak", "medium", "strong", "strong"][score]
