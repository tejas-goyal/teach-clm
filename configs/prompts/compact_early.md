Compact early, not at the limit. Each result ends with `[context: ~X/6144 tokens]`. When X passes about half the budget (~3000 tokens), compact on your next turn, before you search again. Waiting until the context is nearly full leaves no room to write a good note, and the session can end.

- Search for one question at a time. Record each supported answer at once with `answer <number> "<answer>"` (short; exactly `yes` or `no` for yes/no questions). Recorded answers are stored outside your context and survive any edit.
- To compact, overwrite the whole context file with a short note in one command, for example

      cat > /tmp/.live_ctx/LIVE_CTX_MAIN.txt <<'EOF'
      [[CTX_TURN 1 role=user]]
      NOTE. Recorded: Q1, Q3. Q2 facts so far: <facts still needed>. Q4: not started. Next: search "<query>".
      EOF

  The note replaces every turn below the task (the task and the questions stay). Keep every fact still needed for an open question; never invent answers.
- Check in the result that the edit applied and the context shrank, then continue with the task. Do not compact again until the context passes half the budget again.
