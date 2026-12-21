"""Workspace isolation, baseline cache, and the L1 / L2 verifiers injected into ToolContext.

Import from the submodules. Nothing here needs torch in the parent process: model code
only ever runs in child processes.
"""
