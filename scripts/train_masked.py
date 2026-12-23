"""Run mlx_lm LoRA with raw (non-chat-template) prompt-masked completions.

Patches mlx_lm.tuner.datasets.CompletionsDataset.process in memory so that
{"prompt": ..., "completion": ...} JSONL rows are tokenized directly without
apply_chat_template, matching raw text-completion evaluation in scripts/evaluate.py.
"""

import mlx_lm.lora as lora
import mlx_lm.tuner.datasets as ds


def raw_completions_process(self, d):
    prompt = d[self.prompt_key]
    completion = d[self.completion_key]

    p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = self.tokenizer.encode(prompt + completion, add_special_tokens=False)

    if full_ids[: len(p_ids)] != p_ids:
        c_ids = self.tokenizer.encode(completion, add_special_tokens=False)
        full_ids = p_ids + c_ids

    eos_id = self.tokenizer.eos_token_id
    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
        full_ids.append(eos_id)

    if self.mask_prompt:
        offset = min(len(p_ids), max(0, len(full_ids) - 1))
        return (full_ids, offset)

    return (full_ids, 0)


def main():
    ds.CompletionsDataset.process = raw_completions_process
    lora.main()


if __name__ == "__main__":
    main()
