def __getattr__(name):
    raise RuntimeError(f"pygame stub active: {name!r} unavailable (pygame not installed, no internet to install it)")
