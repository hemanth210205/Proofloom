"""Shared test configuration.

Forces the test environment before any application module reads settings, so the unit suite
never depends on a developer's `.env` or on external services.
"""

import asyncio
import os
import sys

os.environ["PL_ENV"] = "test"
os.environ.setdefault("PL_AUTH__JWT_SECRET", "test-secret-" + "x" * 40)
os.environ.setdefault("PL_LOG_JSON", "false")

# psycopg's async mode cannot use Windows' default ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
