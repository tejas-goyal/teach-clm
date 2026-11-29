# Lessons

(format: [date] | what went wrong | rule to prevent it)
- [2026-11-10] | Described the RL design from proposal_v2.md (outcome reward stays the main term, full rollouts) after the user said the intent is teacher-only reward given early, with no final outcome reward in training | When the written docs and the user's stated design disagree, the user's statement wins; flag the doc as stale instead of quoting it back
- [2026-11-29] | Launched a multi-task run with an unquoted `$TASKS` variable; the shell here is zsh, which does not split it, so the runner got one bad path and exited while the other half of the comparison ran for 20 minutes. Its error was hidden because Python's piped output is buffered and my grep only kept "done" lines | Launch multi-argument runs from a bash script with arrays, set PYTHONUNBUFFERED=1 when piping, and confirm from the run folders that every side has actually started before waiting on it
