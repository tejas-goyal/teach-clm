"""The teacher: scores a reply to a context using what the model cannot know, the gold answer and
the evidence it rests on. `needs` is the task-independent part; one module per dataset says what a
task needs (`bcp` for BrowseComp-Plus)."""
