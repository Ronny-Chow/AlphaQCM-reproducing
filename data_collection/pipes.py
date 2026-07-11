# Windows-compatible pipes module stub for fire library

def quote(s):
    """Return a shell-escaped version of the string s."""
    # Simple implementation for Windows
    if not s:
        return '""'
    if ' ' not in s and '\\' not in s and '"' not in s:
        return s
    # Escape existing backslashes
    s = s.replace('\\', '\\\\')
    # Escape double quotes
    s = s.replace('"', '\\"')
    # Add surrounding quotes
    return f'"{s}"'