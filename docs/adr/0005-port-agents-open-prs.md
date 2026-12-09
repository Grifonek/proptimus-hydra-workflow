# Port tickets: agents commit and open PRs into the integration branch

AGENTS.md makes agents git-read-only. For the port of f8625f2 only, the user hands each ticket to a
fresh agent and reviews its work as a PR, so the port's first ticket adds a scoped exception: an
agent working on a port ticket may create `port/<ticket-slug>` from `port/covalent-bonds-rules`,
commit, push it to `origin` and open a PR with base `port/covalent-bonds-rules`. It never merges,
never pushes to develop or main and never force-pushes. The user merges each PR by hand and finally
merges `port/covalent-bonds-rules` into develop. Tickets form a dependency chain, each started only
after the one before it is merged, because they edit the same files (main.py, hydride_services.py,
metal_protonation/core.py).
