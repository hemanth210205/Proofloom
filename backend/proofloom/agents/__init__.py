"""Phase 4 agents: planner, researcher, synthesizer, writer, critic.

Stage 4.0 provides the shared infrastructure only:
* ``store``: the execution/lease protocol and types;
* ``recorder``: running one logical execution under a lease;
* ``budget``: the pre-flight context budget;
* ``refs``: evidence references;
* ``citations``: snapshots and provenance;
* ``render``: Markdown rendering;
* ``prompting``: untrusted-text blocks;
* ``sql_support``: retry and lease SQL.

The agents themselves arrive in Stages 4.2–4.6 (plan v6).
"""
