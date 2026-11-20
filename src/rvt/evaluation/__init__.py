"""Accuracy evaluation: FLORES-200 through the text-only MT path and through
the full speech loop (TTS → server → STT → MT), scored with chrF++/BLEU, ASR
WER and an LLM judge; plus glossary adherence on an author-written set.

Model and network imports stay inside functions, so ``rvt --help`` and the
offline tests don't load them."""
